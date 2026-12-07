import Foundation
import Metal
import Testing

@testable import QwenFieldfareCore

struct Qwen4DeltaNetReference {
    let shape: Qwen4DeltaNetShape
    let qkv: Qwen4QuantizedHost
    let z: Qwen4QuantizedHost
    let a: Qwen4QuantizedHost
    let b: Qwen4QuantizedHost
    let out: Qwen4QuantizedHost
    let conv: [Float]
    let aLog: [Float]
    let dtBias: [Float]
    let norm: [Float]
    var convState: [Float]
    var recurrent: [Float]

    init(archive: Qwen4SafetensorsArchive, layer: Int, shape: Qwen4DeltaNetShape) throws {
        let prefix = "model.layers.\(layer).linear_attn"
        func floats(_ name: String) throws -> [Float] {
            qwen4Halfwords(try archive.bytes(prefix + name)).map(qwen4Float(fromBFloat16:))
        }
        self.shape = shape
        qkv = try Qwen4QuantizedHost(archive: archive, prefix: prefix + ".in_proj_qkv")
        z = try Qwen4QuantizedHost(archive: archive, prefix: prefix + ".in_proj_z")
        a = try Qwen4QuantizedHost(archive: archive, prefix: prefix + ".in_proj_a")
        b = try Qwen4QuantizedHost(archive: archive, prefix: prefix + ".in_proj_b")
        out = try Qwen4QuantizedHost(archive: archive, prefix: prefix + ".out_proj")
        conv = try floats(".conv1d.weight")
        aLog = try floats(".A_log")
        dtBias = try floats(".dt_bias")
        norm = try floats(".norm.weight")
        convState = Array(repeating: 0, count: shape.convStateCount)
        recurrent = Array(repeating: 0, count: shape.recurrentStateCount)
    }

    mutating func step(_ input: [Float]) -> [Float] {
        let dim = shape.headDim
        let mixed = qkv.multiply(input)
        let zValues = z.multiply(input)
        let aValues = a.multiply(input)
        let bValues = b.multiply(input)
        var convOut = [Float](repeating: 0, count: shape.convChannels)
        for c in 0..<shape.convChannels {
            let window = [convState[c * 3], convState[c * 3 + 1], convState[c * 3 + 2], mixed[c]]
            var acc: Float = 0
            for j in 0..<4 {
                acc += window[j] * conv[c * 4 + j]
            }
            convOut[c] = acc / (1 + exp(-acc))
            convState[c * 3] = window[1]
            convState[c * 3 + 1] = window[2]
            convState[c * 3 + 2] = window[3]
        }
        var core = [Float](repeating: 0, count: shape.valueDim)
        for head in 0..<shape.valueHeads {
            let source = head / (shape.valueHeads / shape.keyHeads)
            var q = Array(convOut[(source * dim)..<(source * dim + dim)])
            var k = Array(convOut[(shape.keyDim + source * dim)..<(shape.keyDim + source * dim + dim)])
            let v = Array(convOut[(2 * shape.keyDim + head * dim)..<(2 * shape.keyDim + head * dim + dim)])
            let qScale = 1 / (q.reduce(0) { $0 + $1 * $1 } + 1e-6).squareRoot() / Float(dim).squareRoot()
            let kScale = 1 / (k.reduce(0) { $0 + $1 * $1 } + 1e-6).squareRoot()
            q = q.map { $0 * qScale }
            k = k.map { $0 * kScale }
            let beta = 1 / (1 + exp(-bValues[head]))
            let shifted = aValues[head] + dtBias[head]
            let decay = exp(-exp(aLog[head]) * log(1 + exp(shifted)))
            var headCore = [Float](repeating: 0, count: dim)
            for r in 0..<dim {
                let base = (head * dim + r) * dim
                var memory: Float = 0
                for c in 0..<dim {
                    recurrent[base + c] *= decay
                    memory += recurrent[base + c] * k[c]
                }
                let delta = (v[r] - memory) * beta
                var value: Float = 0
                for c in 0..<dim {
                    recurrent[base + c] += k[c] * delta
                    value += recurrent[base + c] * q[c]
                }
                headCore[r] = value
            }
            let inverse = 1 / (headCore.reduce(0) { $0 + $1 * $1 } / Float(dim) + shape.epsilon).squareRoot()
            for r in 0..<dim {
                let gate = 1 / (1 + exp(-zValues[head * dim + r]))
                core[head * dim + r] = headCore[r] * inverse * norm[r] * gate
            }
        }
        return out.multiply(core)
    }
}

@Suite(.enabled(if: Qwen4LocalModel.isAvailable))
struct Qwen4DeltaNetKernelTests {
    static let layer = ProcessInfo.processInfo.environment["QWEN4_TEST_LAYER"].flatMap(Int.init) ?? 0

    @Test func deltaNetMatchesReferenceOverTwoTokensOnLayerZero() throws {
        let configuration = try Qwen4ModelConfiguration.load(modelDirectory: Qwen4LocalModel.directory.path)
        let shape = Qwen4DeltaNetShape(configuration: configuration.text)
        let archive = try Qwen4SafetensorsArchive(modelDirectory: Qwen4LocalModel.directory)
        let harness = try Qwen4GPUHarness()
        let kernels = try Qwen4DeltaNetKernels(context: harness.context, shape: shape)
        let weights = try Qwen4DeltaNetWeights(archive: archive, layer: Self.layer, context: harness.context)
        let state = try Qwen4DeltaNetState(context: harness.context, shape: shape, label: "layer\(Self.layer)")
        state.reset()
        let scratch = try Qwen4DeltaNetScratch(context: harness.context, shape: shape)
        var reference = try Qwen4DeltaNetReference(archive: archive, layer: Self.layer, shape: shape)
        var generator = Qwen4SeededGenerator(state: 23)

        for token in 0..<2 {
            let input = (0..<shape.hidden).map { _ in Float.random(in: -1...1, using: &generator) }
            let inputBuffer = try harness.buffer(input, "input\(token)")
            let output = try harness.empty(shape.hidden, "output\(token)")
            try harness.run {
                kernels.encode(
                    encoder: $0, weights: weights, state: state, scratch: scratch, input: Qwen4BufferSlice(inputBuffer),
                    output: Qwen4BufferSlice(output))
            }
            let expected = reference.step(input)
            #expect(qwen4MaxRelativeError(harness.read(output, count: shape.hidden), expected) < 2e-3)
        }
        #expect(
            qwen4MaxRelativeError(harness.read(state.recurrent, count: shape.recurrentStateCount), reference.recurrent) < 1e-3)
        #expect(qwen4MaxRelativeError(harness.read(state.conv, count: shape.convStateCount), reference.convState) < 1e-5)
    }
}
