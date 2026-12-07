import Foundation
import Metal
import Testing

@testable import QwenFieldfareCore

struct Qwen4RouterKernelTests {
    static let experts = 512
    static let columns = 2560
    static let topK = 10
    static let groupSize = 64

    @Test func routerMatchesReferenceOnRandomWeights() throws {
        var generator = Qwen4SeededGenerator(state: 3)
        let host = Qwen4QuantizedHost(
            rows: Self.experts, columns: Self.columns, scale: 0.01, groupSize: Self.groupSize, bits: 8,
            generator: &generator)
        let input = (0..<Self.columns).map { _ in Float.random(in: -2...2, using: &generator) }
        try checkRouter(host: host, matrix: nil, input: input)
    }

    @Test(.enabled(if: Qwen4LocalModel.isAvailable)) func routerMatchesReferenceOnCheckpointLayerZero() throws {
        let archive = try Qwen4SafetensorsArchive(modelDirectory: Qwen4LocalModel.directory)
        let prefix = "model.layers.0.mlp.gate"
        let host = try Qwen4QuantizedHost(archive: archive, prefix: prefix, bits: 8)
        #expect(host.rows == Self.experts && host.columns == Self.columns && host.groupSize == Self.groupSize)
        var generator = Qwen4SeededGenerator(state: 5)
        let input = (0..<Self.columns).map { _ in Float.random(in: -1...1, using: &generator) }
        try checkRouter(host: host, matrix: (archive, prefix), input: input)
    }

    private func checkRouter(
        host: Qwen4QuantizedHost, matrix source: (Qwen4SafetensorsArchive, String)?, input: [Float]
    ) throws {
        let harness = try Qwen4GPUHarness()
        let kernels = try Qwen4RouterKernels(
            context: harness.context, experts: Self.experts, columns: Self.columns, topK: Self.topK,
            groupSize: Self.groupSize)
        let gate: Qwen4QuantizedMatrix
        if let source {
            gate = try source.0.quantized(source.1, bits: 8, context: harness.context)
        } else {
            gate = Qwen4QuantizedMatrix(
                weight: Qwen4BufferSlice(try harness.buffer(host.packed, "gate.weight")),
                scales: Qwen4BufferSlice(try harness.buffer(host.scales, "gate.scales")),
                biases: Qwen4BufferSlice(try harness.buffer(host.biases, "gate.biases")),
                rows: host.rows, columns: host.columns, groupSize: host.groupSize, bits: 8)
        }
        let logits = try harness.empty(Self.experts, "logits")
        let indices = try harness.empty(Self.topK, "indices")
        let weights = try harness.empty(Self.topK, "weights")
        let buffers = Qwen4RouterBuffers(
            input: Qwen4BufferSlice(try harness.buffer(input, "input")), logits: Qwen4BufferSlice(logits),
            indices: Qwen4BufferSlice(indices), weights: Qwen4BufferSlice(weights))
        try harness.run { kernels.encode(encoder: $0, gate: gate, buffers: buffers) }

        let expectedLogits = host.multiply(input)
        let gpuLogits = harness.read(logits, count: Self.experts)
        #expect(qwen4MaxRelativeError(gpuLogits, expectedLogits) < 1e-4)

        let order = gpuLogits.indices.sorted { gpuLogits[$0] > gpuLogits[$1] }
        let chosen = Array(order.prefix(Self.topK))
        let top = gpuLogits[chosen[0]]
        let exps = chosen.map { exp(gpuLogits[$0] - top) }
        let total = exps.reduce(0, +)
        #expect(harness.read(indices, count: Self.topK, as: UInt32.self).map(Int.init) == chosen)
        #expect(qwen4MaxRelativeError(harness.read(weights, count: Self.topK), exps.map { $0 / total }) < 1e-5)
    }
}
