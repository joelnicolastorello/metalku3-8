import Foundation
import Metal
import Testing

@testable import QwenFieldfareCore

@Suite(.enabled(if: Qwen4LocalModel.isAvailable))
struct Qwen4CheckpointKernelTests {
    @Test func hyperConnectionMatchesReferenceOnLayerZero() throws {
        let configuration = try Qwen4ModelConfiguration.load(modelDirectory: Qwen4LocalModel.directory.path)
        let shape = Qwen4HyperShape(configuration: configuration.text)
        let archive = try Qwen4SafetensorsArchive(modelDirectory: Qwen4LocalModel.directory)
        let harness = try Qwen4GPUHarness()
        let prefix = "model.layers.\(ProcessInfo.processInfo.environment["QWEN4_TEST_LAYER"].flatMap(Int.init) ?? 0).attn_hyper_connection"
        let normInfo = try archive.info(prefix + ".hc_norm.weight")
        #expect(normInfo.dtype == "BF16")
        #expect(normInfo.shape == [shape.hidden * shape.streams])

        let downPart = try Qwen4QuantizedHost(archive: archive, prefix: prefix + ".input_mix_weight_down")
        let injectPart = try Qwen4QuantizedHost(archive: archive, prefix: prefix + ".block_inject_weight")
        let downHost = Qwen4QuantizedHost(
            rows: downPart.rows + injectPart.rows, columns: downPart.columns, groupSize: downPart.groupSize,
            packed: downPart.packed + injectPart.packed, scales: downPart.scales + injectPart.scales,
            biases: downPart.biases + injectPart.biases)
        let upHost = try Qwen4QuantizedHost(archive: archive, prefix: prefix + ".input_mix_weight_up")
        #expect(downHost.rows == shape.lowrank + shape.streams)
        #expect(downHost.columns == shape.hidden * shape.streams)
        #expect(upHost.rows == shape.hidden * shape.streams)
        #expect(upHost.columns == shape.lowrank)

        let weights = Qwen4HyperConnectionWeights(
            norm: try archive.centeredNorm(prefix + ".hc_norm.weight", context: harness.context),
            down: try archive.quantizedConcatenated(
                [prefix + ".input_mix_weight_down", prefix + ".block_inject_weight"], context: harness.context),
            up: try archive.quantized(prefix + ".input_mix_weight_up", context: harness.context))
        let kernels = try Qwen4HyperConnectionKernels(context: harness.context, shape: shape, downRows: downHost.rows)

        var generator = Qwen4SeededGenerator(state: 13)
        let hyperValues = (0..<(shape.hidden * shape.streams)).map { _ in Float.random(in: -1...1, using: &generator) }
        let buffers = Qwen4HyperConnectionBuffers(
            hyper: Qwen4BufferSlice(try harness.buffer(hyperValues, "hyper")),
            normed: Qwen4BufferSlice(try harness.empty(shape.hidden * shape.streams, "normed")),
            down: Qwen4BufferSlice(try harness.empty(downHost.rows, "down")),
            mixed: Qwen4BufferSlice(try harness.empty(shape.hidden, "mixed")),
            inject: Qwen4BufferSlice(try harness.empty(shape.streams, "inject")))
        try harness.run { encoder in
            kernels.encodeInjectNorm(encoder: encoder, buffers: buffers, blockOutput: nil, inject: nil, norm: weights.norm)
            Qwen4HyperConnectionKernels.dispatchBarrier(encoder)
            kernels.encodeMix(encoder: encoder, weights: weights, buffers: buffers, writesInject: true)
        }

        let reference = Qwen4HyperReference(
            shape: shape, norm: qwen4Halfwords(try archive.bytes(prefix + ".hc_norm.weight")).map { qwen4CenteredNorm($0) },
            down: downHost, up: upHost)
        let normed = reference.injectNorm(hyper: hyperValues, blockOutput: nil, inject: nil).normed
        let expected = reference.mix(normed: normed)
        #expect(qwen4MaxRelativeError(harness.read(buffers.normed.buffer, count: normed.count), normed) < 1e-4)
        #expect(qwen4MaxRelativeError(harness.read(buffers.mixed.buffer, count: shape.hidden), expected.mixed) < 1e-3)
        #expect(qwen4MaxRelativeError(harness.read(buffers.inject.buffer, count: shape.streams), expected.inject) < 1e-3)
    }
}
