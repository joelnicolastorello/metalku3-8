import Foundation
import Metal

public struct Qwen4AttentionShape: Sendable {
    public let hidden: Int
    public let queryHeads: Int
    public let kvHeads: Int
    public let headDim: Int
    public let rotaryDim: Int
    public let maxPositions: Int
    public let epsilon: Float
    public let ropeTheta: Float
    public let groupSize: Int

    public init(configuration: Qwen4TextConfiguration, maxPositions: Int) {
        hidden = configuration.hiddenSize
        queryHeads = configuration.numAttentionHeads
        kvHeads = configuration.numKeyValueHeads
        headDim = configuration.headDim
        rotaryDim = configuration.rotaryDim
        self.maxPositions = maxPositions
        epsilon = Float(configuration.rmsNormEps)
        ropeTheta = Float(configuration.ropeTheta)
        groupSize = configuration.groupSize
    }

    public var queryDim: Int { queryHeads * headDim }
    public var kvDim: Int { kvHeads * headDim }
    public var cacheCount: Int { kvHeads * maxPositions * headDim }

    var gemvShapes: Set<Qwen4GemvShape> {
        [
            Qwen4GemvShape(rows: 2 * queryDim, columns: hidden, groupSize: groupSize),
            Qwen4GemvShape(rows: kvDim, columns: hidden, groupSize: groupSize),
            Qwen4GemvShape(rows: hidden, columns: queryDim, groupSize: groupSize),
        ]
    }
}

public struct Qwen4AttentionWeights {
    public let q: Qwen4QuantizedMatrix
    public let k: Qwen4QuantizedMatrix
    public let v: Qwen4QuantizedMatrix
    public let o: Qwen4QuantizedMatrix
    public let qNorm: Qwen4BufferSlice
    public let kNorm: Qwen4BufferSlice

    public init(archive: Qwen4SafetensorsArchive, layer: Int, context: Qwen4MetalContext) throws {
        let prefix = "model.layers.\(layer).self_attn"
        q = try archive.quantized(prefix + ".q_proj", context: context)
        k = try archive.quantized(prefix + ".k_proj", context: context)
        v = try archive.quantized(prefix + ".v_proj", context: context)
        o = try archive.quantized(prefix + ".o_proj", context: context)
        qNorm = try archive.centeredNorm(prefix + ".q_norm.weight", context: context)
        kNorm = try archive.centeredNorm(prefix + ".k_norm.weight", context: context)
    }
}

public struct Qwen4AttentionCache {
    public let keys: any MTLBuffer
    public let values: any MTLBuffer

    public init(context: Qwen4MetalContext, shape: Qwen4AttentionShape, label: String) throws {
        keys = try context.makeResidentBuffer(length: shape.cacheCount * 4, label: label + ".keys")
        values = try context.makeResidentBuffer(length: shape.cacheCount * 4, label: label + ".values")
    }
}

public struct Qwen4AttentionScratch {
    public let qProjection: any MTLBuffer
    public let kProjection: any MTLBuffer
    public let vProjection: any MTLBuffer
    public let queries: any MTLBuffer
    public let attended: any MTLBuffer

    public init(context: Qwen4MetalContext, shape: Qwen4AttentionShape) throws {
        qProjection = try context.makeResidentBuffer(length: 2 * shape.queryDim * 4, label: "qwen4.attention.qProjection")
        kProjection = try context.makeResidentBuffer(length: shape.kvDim * 4, label: "qwen4.attention.kProjection")
        vProjection = try context.makeResidentBuffer(length: shape.kvDim * 4, label: "qwen4.attention.vProjection")
        queries = try context.makeResidentBuffer(length: shape.queryDim * 4, label: "qwen4.attention.queries")
        attended = try context.makeResidentBuffer(length: shape.queryDim * 4, label: "qwen4.attention.attended")
    }
}

public final class Qwen4StepState {
    public let buffer: any MTLBuffer

    public init(context: Qwen4MetalContext) throws {
        buffer = try context.makeResidentBuffer(length: 16, label: "qwen4.step")
    }

    public func set(position: Int, token: Int) {
        let words = [UInt32(position), UInt32(token), 0, 0]
        words.withUnsafeBytes { buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
    }
}

public final class Qwen4AttentionKernels {
    public static let maxPositions = 7168
    static let threadsPerThreadgroup = 256

    let shape: Qwen4AttentionShape
    let gemv: Qwen4GemvKernel
    let normRope: any MTLComputePipelineState
    let decode: any MTLComputePipelineState
    let constants: any MTLBuffer
    let table: any MTL4ArgumentTable

    public init(context: Qwen4MetalContext, shape: Qwen4AttentionShape) throws {
        precondition(shape.headDim == 256 && shape.maxPositions <= Self.maxPositions, "decode keeps one head and its scores in threadgroup memory")
        precondition(shape.queryHeads % shape.kvHeads == 0)
        self.shape = shape
        gemv = try Qwen4GemvKernel(context: context, shapes: shape.gemvShapes)
        normRope = try context.pipeline("qwen4_qk_norm_rope")
        decode = try context.pipeline("qwen4_attention_decode")
        constants = try context.makeResidentBuffer(length: 32, label: "qwen4.attention.constants")
        table = try context.makeArgumentTable(bindings: 10)
        let words = [
            UInt32(shape.queryHeads), UInt32(shape.kvHeads), UInt32(shape.headDim), UInt32(shape.rotaryDim),
            UInt32(shape.maxPositions), shape.epsilon.bitPattern, shape.ropeTheta.bitPattern,
            (1 / Float(shape.headDim).squareRoot()).bitPattern,
        ]
        words.withUnsafeBytes { constants.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
    }

    public func encode(
        encoder: any MTL4ComputeCommandEncoder, weights: Qwen4AttentionWeights, cache: Qwen4AttentionCache,
        scratch: Qwen4AttentionScratch, step: Qwen4StepState, input: Qwen4BufferSlice, output: Qwen4BufferSlice
    ) {
        gemv.encode(encoder: encoder, matrix: weights.q, input: input, output: Qwen4BufferSlice(scratch.qProjection))
        gemv.encode(encoder: encoder, matrix: weights.k, input: input, output: Qwen4BufferSlice(scratch.kProjection))
        gemv.encode(encoder: encoder, matrix: weights.v, input: input, output: Qwen4BufferSlice(scratch.vProjection))
        Qwen4HyperConnectionKernels.dispatchBarrier(encoder)

        encoder.setComputePipelineState(normRope)
        table.setAddress(scratch.qProjection.gpuAddress, index: 0)
        table.setAddress(scratch.kProjection.gpuAddress, index: 1)
        table.setAddress(scratch.vProjection.gpuAddress, index: 2)
        table.setAddress(weights.qNorm.address, index: 3)
        table.setAddress(weights.kNorm.address, index: 4)
        table.setAddress(scratch.queries.gpuAddress, index: 5)
        table.setAddress(cache.keys.gpuAddress, index: 6)
        table.setAddress(cache.values.gpuAddress, index: 7)
        table.setAddress(constants.gpuAddress, index: 8)
        table.setAddress(step.buffer.gpuAddress, index: 9)
        encoder.setArgumentTable(table)
        encoder.dispatchThreadgroups(
            threadgroupsPerGrid: MTLSize(width: shape.queryHeads + 2 * shape.kvHeads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: shape.headDim, height: 1, depth: 1))
        Qwen4HyperConnectionKernels.dispatchBarrier(encoder)

        encoder.setComputePipelineState(decode)
        table.setAddress(scratch.queries.gpuAddress, index: 0)
        table.setAddress(cache.keys.gpuAddress, index: 1)
        table.setAddress(cache.values.gpuAddress, index: 2)
        table.setAddress(scratch.qProjection.gpuAddress, index: 3)
        table.setAddress(scratch.attended.gpuAddress, index: 4)
        table.setAddress(constants.gpuAddress, index: 5)
        table.setAddress(step.buffer.gpuAddress, index: 6)
        encoder.setArgumentTable(table)
        encoder.dispatchThreadgroups(
            threadgroupsPerGrid: MTLSize(width: shape.queryHeads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.threadsPerThreadgroup, height: 1, depth: 1))
        Qwen4HyperConnectionKernels.dispatchBarrier(encoder)

        gemv.encode(encoder: encoder, matrix: weights.o, input: Qwen4BufferSlice(scratch.attended), output: output)
    }
}
