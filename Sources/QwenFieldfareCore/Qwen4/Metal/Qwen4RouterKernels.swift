import Foundation
import Metal

public struct Qwen4RouterBuffers {
    public let input: Qwen4BufferSlice
    public let logits: Qwen4BufferSlice
    public let indices: Qwen4BufferSlice
    public let weights: Qwen4BufferSlice

    public init(input: Qwen4BufferSlice, logits: Qwen4BufferSlice, indices: Qwen4BufferSlice, weights: Qwen4BufferSlice) {
        self.input = input
        self.logits = logits
        self.indices = indices
        self.weights = weights
    }
}

public final class Qwen4RouterKernels {
    static let threadsPerThreadgroup = 256
    static let topKThreads = 1024
    static let rowsPerThreadgroup = 8

    let logitsPipeline: any MTLComputePipelineState
    let topKPipeline: any MTLComputePipelineState
    let experts: Int
    let constants: any MTLBuffer
    let table: any MTL4ArgumentTable

    public init(context: Qwen4MetalContext, experts: Int, columns: Int, topK: Int, groupSize: Int) throws {
        precondition(experts <= Self.topKThreads, "the top-k kernel holds one expert per thread")
        precondition(topK <= 32, "the top-k kernel keeps at most 32 winners")
        precondition(columns % 8 == 0 && columns % groupSize == 0, "router rows are read eight values at a time")
        logitsPipeline = try context.pipeline("qwen4_router_logits")
        topKPipeline = try context.pipeline("qwen4_router_top_k")
        self.experts = experts
        constants = try context.makeResidentBuffer(length: 16, label: "qwen4.router.constants")
        table = try context.makeArgumentTable(bindings: 6)
        let words = [UInt32(experts), UInt32(columns), UInt32(topK), UInt32(groupSize)]
        words.withUnsafeBytes { constants.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
    }

    public func encode(encoder: any MTL4ComputeCommandEncoder, gate: Qwen4QuantizedMatrix, buffers: Qwen4RouterBuffers) {
        encoder.setComputePipelineState(logitsPipeline)
        table.setAddress(gate.weight.address, index: 0)
        table.setAddress(gate.scales.address, index: 1)
        table.setAddress(gate.biases.address, index: 2)
        table.setAddress(buffers.input.address, index: 3)
        table.setAddress(buffers.logits.address, index: 4)
        table.setAddress(constants.gpuAddress, index: 5)
        encoder.setArgumentTable(table)
        encoder.dispatchThreadgroups(
            threadgroupsPerGrid: MTLSize(
                width: (experts + Self.rowsPerThreadgroup - 1) / Self.rowsPerThreadgroup, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.threadsPerThreadgroup, height: 1, depth: 1))
        Qwen4HyperConnectionKernels.dispatchBarrier(encoder)

        encoder.setComputePipelineState(topKPipeline)
        table.setAddress(buffers.logits.address, index: 0)
        table.setAddress(buffers.indices.address, index: 1)
        table.setAddress(buffers.weights.address, index: 2)
        table.setAddress(constants.gpuAddress, index: 3)
        encoder.setArgumentTable(table)
        encoder.dispatchThreadgroups(
            threadgroupsPerGrid: MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.topKThreads, height: 1, depth: 1))
    }
}
