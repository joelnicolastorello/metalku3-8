import Foundation
import Metal
import Testing

@testable import QwenFieldfareCore

struct Qwen4AttentionReference {
    let shape: Qwen4AttentionShape
    let q: Qwen4QuantizedHost
    let k: Qwen4QuantizedHost
    let v: Qwen4QuantizedHost
    let o: Qwen4QuantizedHost
    let qNorm: [Float]
    let kNorm: [Float]
    var keys: [[[Float]]]
    var values: [[[Float]]]

    init(archive: Qwen4SafetensorsArchive, layer: Int, shape: Qwen4AttentionShape) throws {
        let prefix = "model.layers.\(layer).self_attn"
        self.shape = shape
        q = try Qwen4QuantizedHost(archive: archive, prefix: prefix + ".q_proj")
        k = try Qwen4QuantizedHost(archive: archive, prefix: prefix + ".k_proj")
        v = try Qwen4QuantizedHost(archive: archive, prefix: prefix + ".v_proj")
        o = try Qwen4QuantizedHost(archive: archive, prefix: prefix + ".o_proj")
        qNorm = qwen4Halfwords(try archive.bytes(prefix + ".q_norm.weight")).map(qwen4Float(fromBFloat16:))
        kNorm = qwen4Halfwords(try archive.bytes(prefix + ".k_norm.weight")).map(qwen4Float(fromBFloat16:))
        keys = Array(repeating: [], count: shape.kvHeads)
        values = Array(repeating: [], count: shape.kvHeads)
    }

    func normRope(_ x: [Float], weight: [Float], position: Int) -> [Float] {
        let inverse = 1 / (x.reduce(0) { $0 + $1 * $1 } / Float(x.count) + shape.epsilon).squareRoot()
        let normed = zip(x, weight).map { $0 * inverse * $1 }
        var result = normed
        let half = shape.rotaryDim / 2
        for d in 0..<shape.rotaryDim {
            let pair = d % half
            let angle = Double(position) * pow(Double(shape.ropeTheta), -Double(2 * pair) / Double(shape.rotaryDim))
            let c = Float(cos(angle))
            let s = Float(sin(angle))
            result[d] = d < half ? normed[pair] * c - normed[pair + half] * s : normed[pair] * s + normed[pair + half] * c
        }
        return result
    }

    mutating func step(_ input: [Float], position: Int) -> [Float] {
        let dim = shape.headDim
        let qp = q.multiply(input)
        let kp = k.multiply(input)
        let vp = v.multiply(input)
        for head in 0..<shape.kvHeads {
            keys[head].append(normRope(Array(kp[(head * dim)..<(head * dim + dim)]), weight: kNorm, position: position))
            values[head].append(Array(vp[(head * dim)..<(head * dim + dim)]))
        }
        var attended = [Float](repeating: 0, count: shape.queryDim)
        let scale = 1 / Float(dim).squareRoot()
        for head in 0..<shape.queryHeads {
            let query = normRope(Array(qp[(head * 2 * dim)..<(head * 2 * dim + dim)]), weight: qNorm, position: position)
            let kvHead = head / (shape.queryHeads / shape.kvHeads)
            let scores = keys[kvHead].map { key in zip(key, query).reduce(0) { $0 + $1.0 * $1.1 } * scale }
            let maximum = scores.max()!
            let weights = scores.map { exp($0 - maximum) }
            let total = weights.reduce(0, +)
            for d in 0..<dim {
                var acc: Float = 0
                for (t, weight) in weights.enumerated() {
                    acc += weight * values[kvHead][t][d]
                }
                let gate = qp[head * 2 * dim + dim + d]
                attended[head * dim + d] = acc / total / (1 + exp(-gate))
            }
        }
        return o.multiply(attended)
    }
}

@Suite(.enabled(if: Qwen4LocalModel.isAvailable))
struct Qwen4AttentionKernelTests {
    @Test func attentionMatchesReferenceOverThreeTokensOnLayerThree() throws {
        let configuration = try Qwen4ModelConfiguration.load(modelDirectory: Qwen4LocalModel.directory.path)
        let shape = Qwen4AttentionShape(configuration: configuration.text, maxPositions: 64)
        let archive = try Qwen4SafetensorsArchive(modelDirectory: Qwen4LocalModel.directory)
        let harness = try Qwen4GPUHarness()
        let kernels = try Qwen4AttentionKernels(context: harness.context, shape: shape)
        let weights = try Qwen4AttentionWeights(archive: archive, layer: 3, context: harness.context)
        let cache = try Qwen4AttentionCache(context: harness.context, shape: shape, label: "layer3")
        let scratch = try Qwen4AttentionScratch(context: harness.context, shape: shape)
        let step = try Qwen4StepState(context: harness.context)
        var reference = try Qwen4AttentionReference(archive: archive, layer: 3, shape: shape)
        var generator = Qwen4SeededGenerator(state: 29)

        for position in 0..<3 {
            let input = (0..<shape.hidden).map { _ in Float.random(in: -1...1, using: &generator) }
            let inputBuffer = try harness.buffer(input, "input\(position)")
            let output = try harness.empty(shape.hidden, "output\(position)")
            step.set(position: position, token: 0)
            try harness.run {
                kernels.encode(
                    encoder: $0, weights: weights, cache: cache, scratch: scratch, step: step,
                    input: Qwen4BufferSlice(inputBuffer), output: Qwen4BufferSlice(output))
            }
            let expected = reference.step(input, position: position)
            #expect(qwen4MaxRelativeError(harness.read(output, count: shape.hidden), expected) < 2e-3)
        }
    }
}
