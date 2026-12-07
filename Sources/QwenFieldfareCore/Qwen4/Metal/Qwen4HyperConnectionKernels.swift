import Foundation
import Metal

public struct Qwen4BufferSlice {
    public let buffer: any MTLBuffer
    public let offset: Int

    public init(_ buffer: any MTLBuffer, offset: Int = 0) {
        self.buffer = buffer
        self.offset = offset
    }

    var address: MTLGPUAddress {
        buffer.gpuAddress + UInt64(offset)
    }
}

public struct Qwen4QuantizedMatrix {
    public let weight: Qwen4BufferSlice
    public let scales: Qwen4BufferSlice
    public let biases: Qwen4BufferSlice
    public let rows: Int
    public let columns: Int
    public let groupSize: Int
    public let bits: Int

    public init(
        weight: Qwen4BufferSlice, scales: Qwen4BufferSlice, biases: Qwen4BufferSlice, rows: Int, columns: Int,
        groupSize: Int, bits: Int = 4
    ) {
        precondition(columns % 32 == 0 && columns % groupSize == 0, "quantized rows need whole groups of at least 32 columns")
        self.groupSize = groupSize
        self.bits = bits
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.rows = rows
        self.columns = columns
    }
}

public struct Qwen4HyperConnectionWeights {
    public let norm: Qwen4BufferSlice
    public let down: Qwen4QuantizedMatrix
    public let up: Qwen4QuantizedMatrix

    public init(norm: Qwen4BufferSlice, down: Qwen4QuantizedMatrix, up: Qwen4QuantizedMatrix) {
        self.norm = norm
        self.down = down
        self.up = up
    }
}

public struct Qwen4HyperConnectionBuffers {
    public let hyper: Qwen4BufferSlice
    public let normed: Qwen4BufferSlice
    public let down: Qwen4BufferSlice
    public let mixed: Qwen4BufferSlice
    public let inject: Qwen4BufferSlice

    public init(
        hyper: Qwen4BufferSlice, normed: Qwen4BufferSlice, down: Qwen4BufferSlice,
        mixed: Qwen4BufferSlice, inject: Qwen4BufferSlice
    ) {
        self.hyper = hyper
        self.normed = normed
        self.down = down
        self.mixed = mixed
        self.inject = inject
    }
}

public struct Qwen4HyperShape: Sendable {
    public let hidden: Int
    public let streams: Int
    public let lowrank: Int
    public let epsilon: Float
    public let groupSize: Int

    public init(hidden: Int, streams: Int, lowrank: Int, epsilon: Float, groupSize: Int) {
        self.groupSize = groupSize
        self.hidden = hidden
        self.streams = streams
        self.lowrank = lowrank
        self.epsilon = epsilon
    }

    public init(configuration: Qwen4TextConfiguration) {
        self.init(
            hidden: configuration.hiddenSize, streams: configuration.hcCount,
            lowrank: configuration.hcLowrank, epsilon: Float(configuration.rmsNormEps),
            groupSize: configuration.groupSize)
    }
}

public final class Qwen4HyperConnectionKernels {
    static let threadsPerThreadgroup = 256
    static let rowsPerThreadgroup = 8
    static let bindings = 8

    let injectNorm: any MTLComputePipelineState
    let gemv: any MTLComputePipelineState
    let upMix: any MTLComputePipelineState
    let shape: Qwen4HyperShape
    let constants: any MTLBuffer
    let table: any MTL4ArgumentTable

    static let injectOffset = 0
    static let normOffset = 16
    static let downGemvOffset = 32
    static let upMixInjectOffset = 48
    static let upMixFinalOffset = 80

    public init(context: Qwen4MetalContext, shape: Qwen4HyperShape, downRows: Int) throws {
        injectNorm = try context.pipeline("qwen4_inject_norm")
        gemv = try context.pipeline("qwen4_q4_gemv")
        upMix = try context.pipeline("qwen4_hc_up_mix")
        self.shape = shape
        constants = try context.makeResidentBuffer(length: 112, label: "qwen4.hyper.constants")
        table = try context.makeArgumentTable(bindings: Self.bindings)
        Self.writeConstants(into: constants, shape: shape, downRows: downRows)
    }

    static func writeConstants(into buffer: any MTLBuffer, shape: Qwen4HyperShape, downRows: Int) {
        let base = buffer.contents()
        let hidden = UInt32(shape.hidden)
        let streams = UInt32(shape.streams)
        let lowrank = UInt32(shape.lowrank)
        let eps = shape.epsilon.bitPattern
        let words: [(Int, [UInt32])] = [
            (injectOffset, [hidden, streams, 1, eps]),
            (normOffset, [hidden, streams, 0, eps]),
            (downGemvOffset, [UInt32(downRows), hidden * streams, UInt32(Qwen4GemvKernel.split(Qwen4GemvShape(rows: downRows, columns: shape.hidden * shape.streams, groupSize: shape.groupSize))), UInt32(shape.groupSize)]),
            (upMixInjectOffset, [hidden, streams, lowrank, 1, UInt32(shape.groupSize), 0, 0, 0]),
            (upMixFinalOffset, [hidden, streams, lowrank, 0, UInt32(shape.groupSize), 0, 0, 0]),
        ]
        for (offset, values) in words {
            values.withUnsafeBytes { base.advanced(by: offset).copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        }
    }

    public func encodeInjectNorm(
        encoder: any MTL4ComputeCommandEncoder, buffers: Qwen4HyperConnectionBuffers,
        blockOutput: Qwen4BufferSlice?, inject: Qwen4BufferSlice?, norm: Qwen4BufferSlice
    ) {
        encoder.setComputePipelineState(injectNorm)
        table.setAddress(buffers.hyper.address, index: 0)
        table.setAddress((blockOutput ?? buffers.hyper).address, index: 1)
        table.setAddress((inject ?? buffers.inject).address, index: 2)
        table.setAddress(norm.address, index: 3)
        table.setAddress(buffers.normed.address, index: 4)
        let offset = blockOutput == nil ? Self.normOffset : Self.injectOffset
        table.setAddress(constants.gpuAddress + UInt64(offset), index: 5)
        encoder.setArgumentTable(table)
        encoder.dispatchThreadgroups(
            threadgroupsPerGrid: MTLSize(width: shape.streams, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.threadsPerThreadgroup, height: 1, depth: 1))
    }

    public func encodeMix(
        encoder: any MTL4ComputeCommandEncoder, weights: Qwen4HyperConnectionWeights,
        buffers: Qwen4HyperConnectionBuffers, writesInject: Bool
    ) {
        encoder.setComputePipelineState(gemv)
        table.setAddress(weights.down.weight.address, index: 0)
        table.setAddress(weights.down.scales.address, index: 1)
        table.setAddress(weights.down.biases.address, index: 2)
        table.setAddress(buffers.normed.address, index: 3)
        table.setAddress(buffers.down.address, index: 4)
        table.setAddress(constants.gpuAddress + UInt64(Self.downGemvOffset), index: 5)
        encoder.setArgumentTable(table)
        let downGroups = Qwen4GemvKernel.threadgroups(Qwen4GemvShape(rows: weights.down.rows, columns: weights.down.columns, groupSize: weights.down.groupSize))
        encoder.dispatchThreadgroups(
            threadgroupsPerGrid: MTLSize(width: downGroups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.threadsPerThreadgroup, height: 1, depth: 1))
        Self.dispatchBarrier(encoder)

        encoder.setComputePipelineState(upMix)
        table.setAddress(buffers.down.address, index: 0)
        table.setAddress(weights.up.weight.address, index: 1)
        table.setAddress(weights.up.scales.address, index: 2)
        table.setAddress(weights.up.biases.address, index: 3)
        table.setAddress(buffers.normed.address, index: 4)
        table.setAddress(buffers.mixed.address, index: 5)
        table.setAddress(buffers.inject.address, index: 6)
        let paramsOffset = writesInject ? Self.upMixInjectOffset : Self.upMixFinalOffset
        table.setAddress(constants.gpuAddress + UInt64(paramsOffset), index: 7)
        encoder.setArgumentTable(table)
        let upGroups = (shape.hidden + Self.rowsPerThreadgroup - 1) / Self.rowsPerThreadgroup
        encoder.dispatchThreadgroups(
            threadgroupsPerGrid: MTLSize(width: upGroups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.threadsPerThreadgroup, height: 1, depth: 1))
    }

    public static func dispatchBarrier(_ encoder: any MTL4ComputeCommandEncoder) {
        encoder.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
    }
}
