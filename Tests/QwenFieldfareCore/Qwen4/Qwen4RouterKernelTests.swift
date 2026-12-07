import Foundation
import Metal
import Testing

@testable import QwenFieldfareCore

struct Qwen4RouterKernelTests {
    static let experts = 256
    static let columns = 2048
    static let topK = 8

    @Test func routerMatchesReferenceOnRandomWeights() throws {
        var generator = Qwen4SeededGenerator(state: 3)
        let gate = (0..<(Self.experts * Self.columns)).map { _ in
            qwen4BFloat16(Float.random(in: -0.05...0.05, using: &generator))
        }
        let input = (0..<Self.columns).map { _ in Float.random(in: -2...2, using: &generator) }
        try checkRouter(gateBits: gate, gateBuffer: nil, input: input)
    }

    @Test(.enabled(if: Qwen4LocalModel.isAvailable)) func routerMatchesReferenceOnCheckpointLayerZero() throws {
        let archive = try Qwen4SafetensorsArchive(modelDirectory: Qwen4LocalModel.directory)
        let name = "model.layers.0.mlp.gate.weight"
        #expect(try archive.info(name).shape == [Self.experts, Self.columns])
        var generator = Qwen4SeededGenerator(state: 5)
        let input = (0..<Self.columns).map { _ in Float.random(in: -1...1, using: &generator) }
        try checkRouter(gateBits: qwen4Halfwords(try archive.bytes(name)), gateBuffer: (archive, name), input: input)
    }

    private func checkRouter(
        gateBits: [UInt16], gateBuffer: (Qwen4SafetensorsArchive, String)?, input: [Float]
    ) throws {
        let harness = try Qwen4GPUHarness()
        let kernels = try Qwen4RouterKernels(
            context: harness.context, experts: Self.experts, columns: Self.columns, topK: Self.topK)
        let gate =
            try gateBuffer.map { try $0.0.slice($0.1, dtype: "BF16", context: harness.context) }
            ?? Qwen4BufferSlice(try harness.buffer(gateBits, "gate"))
        let logits = try harness.empty(Self.experts, "logits")
        let indices = try harness.empty(Self.topK, of: UInt32.self, "indices")
        let weights = try harness.empty(Self.topK, "weights")
        let buffers = Qwen4RouterBuffers(
            input: Qwen4BufferSlice(try harness.buffer(input, "input")), logits: Qwen4BufferSlice(logits),
            indices: Qwen4BufferSlice(indices), weights: Qwen4BufferSlice(weights))
        try harness.run { kernels.encode(encoder: $0, gate: gate, buffers: buffers) }

        let expectedLogits = (0..<Self.experts).map { row -> Float in
            var acc: Double = 0
            for column in 0..<Self.columns {
                acc += Double(qwen4Float(fromBFloat16: gateBits[row * Self.columns + column])) * Double(input[column])
            }
            return Float(acc)
        }
        let gpuLogits = harness.read(logits, count: Self.experts)
        #expect(qwen4MaxRelativeError(gpuLogits, expectedLogits) < 1e-5)

        let order = gpuLogits.indices.sorted { gpuLogits[$0] > gpuLogits[$1] }
        let chosen = Array(order.prefix(Self.topK))
        let top = gpuLogits[chosen[0]]
        let exps = chosen.map { exp(gpuLogits[$0] - top) }
        let total = exps.reduce(0, +)
        #expect(harness.read(indices, count: Self.topK, as: UInt32.self).map(Int.init) == chosen)
        #expect(qwen4MaxRelativeError(harness.read(weights, count: Self.topK), exps.map { $0 / total }) < 1e-5)
    }
}
