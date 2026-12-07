import Foundation
import Metal

public struct Qwen4DeltaNetShape: Sendable {
    public let hidden: Int
    public let keyHeads: Int
    public let valueHeads: Int
    public let headDim: Int
    public let epsilon: Float
    public let groupSize: Int

    public init(hidden: Int, keyHeads: Int, valueHeads: Int, headDim: Int, epsilon: Float, groupSize: Int) {
        self.groupSize = groupSize
        self.hidden = hidden
        self.keyHeads = keyHeads
        self.valueHeads = valueHeads
        self.headDim = headDim
        self.epsilon = epsilon
    }

    public init(configuration: Qwen4TextConfiguration) {
        self.init(
            hidden: configuration.hiddenSize, keyHeads: configuration.linearNumKeyHeads,
            valueHeads: configuration.linearNumValueHeads, headDim: configuration.linearValueHeadDim,
            epsilon: Float(configuration.rmsNormEps), groupSize: configuration.groupSize)
    }

    public var keyDim: Int { keyHeads * headDim }
    public var valueDim: Int { valueHeads * headDim }
    public var convChannels: Int { 2 * keyDim + valueDim }
    public var convStateCount: Int { convChannels * 3 }
    public var recurrentStateCount: Int { valueHeads * headDim * headDim }

    var gemvShapes: Set<Qwen4GemvShape> {
        [
            Qwen4GemvShape(rows: convChannels, columns: hidden, groupSize: groupSize),
            Qwen4GemvShape(rows: valueDim, columns: hidden, groupSize: groupSize),
            Qwen4GemvShape(rows: valueHeads, columns: hidden, groupSize: groupSize),
            Qwen4GemvShape(rows: hidden, columns: valueDim, groupSize: groupSize),
        ]
    }
}

public struct Qwen4DeltaNetWeights {
    public let qkv: Qwen4QuantizedMatrix
    public let z: Qwen4QuantizedMatrix
    public let a: Qwen4QuantizedMatrix
    public let b: Qwen4QuantizedMatrix
    public let out: Qwen4QuantizedMatrix
    public let conv: Qwen4BufferSlice
    public let aLog: Qwen4BufferSlice
    public let dtBias: Qwen4BufferSlice
    public let norm: Qwen4BufferSlice

    public init(archive: Qwen4SafetensorsArchive, layer: Int, context: Qwen4MetalContext) throws {
        let prefix = "model.layers.\(layer).linear_attn"
        qkv = try archive.quantized(prefix + ".in_proj_qkv", context: context)
        z = try archive.quantized(prefix + ".in_proj_z", context: context)
        a = try archive.quantized(prefix + ".in_proj_a", context: context)
        b = try archive.quantized(prefix + ".in_proj_b", context: context)
        out = try archive.quantized(prefix + ".out_proj", context: context)
        conv = try archive.slice(prefix + ".conv1d.weight", dtype: "BF16", context: context)
        aLog = try archive.slice(prefix + ".A_log", dtype: "BF16", context: context)
        dtBias = try archive.slice(prefix + ".dt_bias", dtype: "BF16", context: context)
        norm = try archive.slice(prefix + ".norm.weight", dtype: "BF16", context: context)
    }
}

public struct Qwen4DeltaNetState {
    public let conv: any MTLBuffer
    public let recurrent: any MTLBuffer

    public init(context: Qwen4MetalContext, shape: Qwen4DeltaNetShape, label: String) throws {
        conv = try context.makeResidentBuffer(length: shape.convStateCount * 4, label: label + ".conv")
        recurrent = try context.makeResidentBuffer(length: shape.recurrentStateCount * 4, label: label + ".recurrent")
    }

    public func reset() {
        memset(conv.contents(), 0, conv.length)
        memset(recurrent.contents(), 0, recurrent.length)
    }
}

public struct Qwen4DeltaNetScratch {
    public let qkv: any MTLBuffer
    public let z: any MTLBuffer
    public let a: any MTLBuffer
    public let b: any MTLBuffer
    public let convOut: any MTLBuffer
    public let core: any MTLBuffer

    public init(context: Qwen4MetalContext, shape: Qwen4DeltaNetShape) throws {
        qkv = try context.makeResidentBuffer(length: shape.convChannels * 4, label: "qwen4.deltanet.qkv")
        z = try context.makeResidentBuffer(length: shape.valueDim * 4, label: "qwen4.deltanet.z")
        a = try context.makeResidentBuffer(length: shape.valueHeads * 4, label: "qwen4.deltanet.a")
        b = try context.makeResidentBuffer(length: shape.valueHeads * 4, label: "qwen4.deltanet.b")
        convOut = try context.makeResidentBuffer(length: shape.convChannels * 4, label: "qwen4.deltanet.convOut")
        core = try context.makeResidentBuffer(length: shape.valueDim * 4, label: "qwen4.deltanet.core")
    }
}

public final class Qwen4DeltaNetKernels {
    static let stepThreads = 512
    let shape: Qwen4DeltaNetShape
    let gemv: Qwen4GemvKernel
    let convPipeline: any MTLComputePipelineState
    let stepPipeline: any MTLComputePipelineState
    let constants: any MTLBuffer
    let table: any MTL4ArgumentTable

    public init(context: Qwen4MetalContext, shape: Qwen4DeltaNetShape) throws {
        precondition(shape.headDim == 128, "the DeltaNet step keeps one 128-wide head per threadgroup")
        precondition(shape.valueHeads % shape.keyHeads == 0)
        self.shape = shape
        gemv = try Qwen4GemvKernel(context: context, shapes: shape.gemvShapes)
        convPipeline = try context.pipeline("qwen4_conv_step")
        stepPipeline = try context.pipeline("qwen4_deltanet_step")
        constants = try context.makeResidentBuffer(length: 32, label: "qwen4.deltanet.constants")
        table = try context.makeArgumentTable(bindings: 10)
        let words = [
            UInt32(shape.convChannels), UInt32(shape.keyHeads), UInt32(shape.valueHeads), UInt32(shape.headDim),
            shape.epsilon.bitPattern, 0, 0, 0,
        ]
        words.withUnsafeBytes { constants.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
    }

    public func encode(
        encoder: any MTL4ComputeCommandEncoder, weights: Qwen4DeltaNetWeights, state: Qwen4DeltaNetState,
        scratch: Qwen4DeltaNetScratch, input: Qwen4BufferSlice, output: Qwen4BufferSlice
    ) {
        gemv.encode(encoder: encoder, matrix: weights.qkv, input: input, output: Qwen4BufferSlice(scratch.qkv))
        gemv.encode(encoder: encoder, matrix: weights.z, input: input, output: Qwen4BufferSlice(scratch.z))
        gemv.encode(encoder: encoder, matrix: weights.a, input: input, output: Qwen4BufferSlice(scratch.a))
        gemv.encode(encoder: encoder, matrix: weights.b, input: input, output: Qwen4BufferSlice(scratch.b))
        Qwen4HyperConnectionKernels.dispatchBarrier(encoder)

        encoder.setComputePipelineState(convPipeline)
        table.setAddress(scratch.qkv.gpuAddress, index: 0)
        table.setAddress(state.conv.gpuAddress, index: 1)
        table.setAddress(weights.conv.address, index: 2)
        table.setAddress(scratch.convOut.gpuAddress, index: 3)
        table.setAddress(constants.gpuAddress, index: 4)
        encoder.setArgumentTable(table)
        encoder.dispatchThreadgroups(
            threadgroupsPerGrid: MTLSize(width: (shape.convChannels + 255) / 256, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        Qwen4HyperConnectionKernels.dispatchBarrier(encoder)

        encoder.setComputePipelineState(stepPipeline)
        table.setAddress(scratch.convOut.gpuAddress, index: 0)
        table.setAddress(scratch.z.gpuAddress, index: 1)
        table.setAddress(scratch.a.gpuAddress, index: 2)
        table.setAddress(scratch.b.gpuAddress, index: 3)
        table.setAddress(weights.aLog.address, index: 4)
        table.setAddress(weights.dtBias.address, index: 5)
        table.setAddress(state.recurrent.gpuAddress, index: 6)
        table.setAddress(weights.norm.address, index: 7)
        table.setAddress(scratch.core.gpuAddress, index: 8)
        table.setAddress(constants.gpuAddress, index: 9)
        encoder.setArgumentTable(table)
        encoder.dispatchThreadgroups(
            threadgroupsPerGrid: MTLSize(width: shape.valueHeads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.stepThreads, height: 1, depth: 1))
        Qwen4HyperConnectionKernels.dispatchBarrier(encoder)

        gemv.encode(encoder: encoder, matrix: weights.out, input: Qwen4BufferSlice(scratch.core), output: output)
    }
}
