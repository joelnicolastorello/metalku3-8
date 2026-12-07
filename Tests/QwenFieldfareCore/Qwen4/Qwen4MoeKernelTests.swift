import Foundation
import Metal
import Testing

@testable import QwenFieldfareCore

struct Qwen4ExpertHost {
    let gate: Qwen4QuantizedHost
    let up: Qwen4QuantizedHost
    let down: Qwen4QuantizedHost
    let index: Int
    let intermediate: Int
    let hidden: Int

    func output(_ input: [Float]) -> [Float] {
        let rows = index * intermediate..<(index + 1) * intermediate
        let gates = gate.multiply(input, rows: rows)
        let ups = up.multiply(input, rows: rows)
        let activations = zip(gates, ups).map { g, u in g / (1 + exp(-g)) * u }
        return down.multiply(activations, rows: index * hidden..<(index + 1) * hidden)
    }
}

enum Qwen4MoeReference {
    static func output(
        input: [Float], routed: [Qwen4ExpertHost], weights: [Float], shared: Qwen4ExpertHost,
        sharedGate: Qwen4QuantizedHost
    ) -> [Float] {
        let gate = sharedGate.multiply(input)[0]
        var total = shared.output(input).map { $0 / (1 + exp(-gate)) }
        for (expert, weight) in zip(routed, weights) {
            for (i, value) in expert.output(input).enumerated() {
                total[i] += weight * value
            }
        }
        return total
    }
}

struct Qwen4MoeKernelTests {
    static let hidden = 2560
    static let intermediate = 640
    static let routed = 10
    static let experts = 512
    static let groupSize = 32
    static let gateGroupSize = 64
    static let layout = Qwen4ExpertLayout(hidden: hidden, intermediate: intermediate, groupSize: groupSize)

    @Test func moeMatchesReferenceOnRandomCacheSlots() throws {
        let harness = try Qwen4GPUHarness()
        var generator = Qwen4SeededGenerator(state: 17)
        let slots = Self.routed + 1
        let arena = try harness.context.makeResidentBuffer(
            length: slots * Self.layout.slotByteLength, label: "arena")
        var hosts: [Qwen4ExpertHost] = []
        for slot in 0..<slots {
            let gate = Qwen4QuantizedHost(
                rows: Self.intermediate, columns: Self.hidden, scale: 0.02, groupSize: Self.groupSize, generator: &generator)
            let up = Qwen4QuantizedHost(
                rows: Self.intermediate, columns: Self.hidden, scale: 0.02, groupSize: Self.groupSize, generator: &generator)
            let down = Qwen4QuantizedHost(
                rows: Self.hidden, columns: Self.intermediate, scale: 0.05, groupSize: Self.groupSize, generator: &generator)
            var cursor = arena.contents().advanced(by: slot * Self.layout.slotByteLength)
            for projection in [gate, up, down] {
                for part in [projection.packed.withUnsafeBytes { Array($0) }, projection.scales.withUnsafeBytes { Array($0) },
                    projection.biases.withUnsafeBytes { Array($0) }]
                {
                    part.withUnsafeBytes { cursor.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
                    cursor = cursor.advanced(by: part.count)
                }
            }
            hosts.append(
                Qwen4ExpertHost(gate: gate, up: up, down: down, index: 0, intermediate: Self.intermediate, hidden: Self.hidden))
        }
        let sharedGateHost = Qwen4QuantizedHost(
            rows: 1, columns: Self.hidden, scale: 0.02, groupSize: Self.gateGroupSize, bits: 8, generator: &generator)
        let sharedGate = try Qwen4QuantizedMatrix(
            weight: Qwen4BufferSlice(harness.buffer(sharedGateHost.packed, "sharedGate.weight")),
            scales: Qwen4BufferSlice(harness.buffer(sharedGateHost.scales, "sharedGate.scales")),
            biases: Qwen4BufferSlice(harness.buffer(sharedGateHost.biases, "sharedGate.biases")),
            rows: 1, columns: Self.hidden, groupSize: Self.gateGroupSize, bits: 8)

        let table = try Qwen4ExpertTable(context: harness.context, routed: Self.routed, label: "experts")
        for position in 0..<Self.routed {
            table.setRouted(
                position,
                Qwen4ExpertAddresses(
                    slotAddress: arena.gpuAddress + UInt64(position * Self.layout.slotByteLength), layout: Self.layout))
        }
        table.setShared(
            Qwen4ExpertAddresses(
                slotAddress: arena.gpuAddress + UInt64(Self.routed * Self.layout.slotByteLength), layout: Self.layout),
            gate: Qwen4QuantAddresses(sharedGate))

        let rawWeights = (0..<Self.routed).map { _ in Float.random(in: 0.1...1, using: &generator) }
        let weights = rawWeights.map { $0 / rawWeights.reduce(0, +) }
        let input = (0..<Self.hidden).map { _ in Float.random(in: -1...1, using: &generator) }
        let output = try runMoe(harness: harness, table: table, input: input, weights: Qwen4BufferSlice(harness.buffer(weights, "w")))

        let expected = Qwen4MoeReference.output(
            input: input, routed: Array(hosts.prefix(Self.routed)), weights: weights, shared: hosts[Self.routed],
            sharedGate: sharedGateHost)
        #expect(qwen4MaxRelativeError(output, expected) < 1e-3)
    }

    @Test(.enabled(if: Qwen4LocalModel.isAvailable)) func moeMatchesReferenceOnCheckpointLayerZero() throws {
        let harness = try Qwen4GPUHarness()
        let archive = try Qwen4SafetensorsArchive(modelDirectory: Qwen4LocalModel.directory)
        let prefix = "model.layers.0.mlp"
        var generator = Qwen4SeededGenerator(state: 19)
        let input = (0..<Self.hidden).map { _ in Float.random(in: -1...1, using: &generator) }
        let inputBuffer = try harness.buffer(input, "input")

        let router = try Qwen4RouterKernels(
            context: harness.context, experts: Self.experts, columns: Self.hidden, topK: Self.routed,
            groupSize: Self.gateGroupSize)
        let indices = try harness.empty(Self.routed, "indices")
        let routingWeights = try harness.empty(Self.routed, "weights")
        let routerBuffers = Qwen4RouterBuffers(
            input: Qwen4BufferSlice(inputBuffer), logits: Qwen4BufferSlice(try harness.empty(Self.experts, "logits")),
            indices: Qwen4BufferSlice(indices), weights: Qwen4BufferSlice(routingWeights))
        let gate = try archive.quantized(prefix + ".gate", bits: 8, context: harness.context)
        try harness.run { router.encode(encoder: $0, gate: gate, buffers: routerBuffers) }
        let chosen = harness.read(indices, count: Self.routed, as: UInt32.self).map(Int.init)
        let weights = harness.read(routingWeights, count: Self.routed)

        let stacked = ["gate_proj", "up_proj", "down_proj"].map { prefix + ".switch_mlp." + $0 }
        let matrices = try stacked.map { try archive.quantized($0, context: harness.context) }
        let shared = try ["gate_proj", "up_proj", "down_proj"].map {
            try archive.quantized(prefix + ".shared_expert." + $0, context: harness.context)
        }
        let sharedGate = try archive.quantized(prefix + ".shared_expert_gate", bits: 8, context: harness.context)
        let table = try Qwen4ExpertTable(context: harness.context, routed: Self.routed, label: "experts")
        for (position, expert) in chosen.enumerated() {
            table.setRouted(
                position,
                Qwen4ExpertAddresses(stacked: matrices[0], up: matrices[1], down: matrices[2], expert: expert, experts: Self.experts))
        }
        table.setShared(
            Qwen4ExpertAddresses(gate: Qwen4QuantAddresses(shared[0]), up: Qwen4QuantAddresses(shared[1]), down: Qwen4QuantAddresses(shared[2])),
            gate: Qwen4QuantAddresses(sharedGate))
        let output = try runMoe(harness: harness, table: table, input: input, weights: Qwen4BufferSlice(routingWeights))

        let hosts = try stacked.map { try Qwen4QuantizedHost(archive: archive, prefix: $0) }
        let sharedHosts = try ["gate_proj", "up_proj", "down_proj"].map {
            try Qwen4QuantizedHost(archive: archive, prefix: prefix + ".shared_expert." + $0)
        }
        let routedHosts = chosen.map {
            Qwen4ExpertHost(gate: hosts[0], up: hosts[1], down: hosts[2], index: $0, intermediate: Self.intermediate, hidden: Self.hidden)
        }
        let sharedHost = Qwen4ExpertHost(
            gate: sharedHosts[0], up: sharedHosts[1], down: sharedHosts[2], index: 0, intermediate: Self.intermediate,
            hidden: Self.hidden)
        let expected = Qwen4MoeReference.output(
            input: input, routed: routedHosts, weights: weights, shared: sharedHost,
            sharedGate: try Qwen4QuantizedHost(archive: archive, prefix: prefix + ".shared_expert_gate", bits: 8))
        #expect(qwen4MaxRelativeError(output, expected) < 1e-3)
    }

    private func runMoe(
        harness: Qwen4GPUHarness, table: Qwen4ExpertTable, input: [Float], weights: Qwen4BufferSlice
    ) throws -> [Float] {
        let kernels = try Qwen4MoeKernels(
            context: harness.context, hidden: Self.hidden, intermediate: Self.intermediate, routed: Self.routed,
            groupSize: Self.groupSize, gateGroupSize: Self.gateGroupSize)
        let output = try harness.empty(Self.hidden, "output")
        let buffers = Qwen4MoeBuffers(
            input: Qwen4BufferSlice(try harness.buffer(input, "moe.input")),
            activations: Qwen4BufferSlice(try harness.empty(kernels.activationCount(), "activations")),
            sharedCoefficient: Qwen4BufferSlice(try harness.empty(1, "sharedCoefficient")),
            routingWeights: weights, output: Qwen4BufferSlice(output))
        try harness.run { kernels.encode(encoder: $0, experts: table, buffers: buffers) }
        return harness.read(output, count: Self.hidden)
    }
}
