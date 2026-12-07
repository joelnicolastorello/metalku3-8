import Foundation
import Metal

public struct Qwen4GemvShape: Hashable, Sendable {
    public let rows: Int
    public let columns: Int

    public init(rows: Int, columns: Int) {
        self.rows = rows
        self.columns = columns
    }
}

public final class Qwen4GemvKernel {
    static let threadsPerThreadgroup = 256
    static let rowsPerThreadgroup = 8
    static let shapeBytes = 8

    let pipeline: any MTLComputePipelineState
    let constants: any MTLBuffer
    let offsets: [Qwen4GemvShape: Int]
    let table: any MTL4ArgumentTable

    public init(context: Qwen4MetalContext, shapes: Set<Qwen4GemvShape>) throws {
        pipeline = try context.pipeline("qwen4_q4_gemv")
        let ordered = shapes.sorted { ($0.rows, $0.columns) < ($1.rows, $1.columns) }
        let constants = try context.makeResidentBuffer(length: ordered.count * Self.shapeBytes, label: "qwen4.gemv.shapes")
        var offsets: [Qwen4GemvShape: Int] = [:]
        for (index, shape) in ordered.enumerated() {
            precondition(shape.columns % 256 == 0, "q4 GEMV needs a multiple of 256 columns")
            let words = [UInt32(shape.rows), UInt32(shape.columns)]
            words.withUnsafeBytes {
                constants.contents().advanced(by: index * Self.shapeBytes).copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }
            offsets[shape] = index * Self.shapeBytes
        }
        self.constants = constants
        self.offsets = offsets
        table = try context.makeArgumentTable(bindings: 6)
    }

    public func encode(
        encoder: any MTL4ComputeCommandEncoder, matrix: Qwen4QuantizedMatrix, input: Qwen4BufferSlice,
        output: Qwen4BufferSlice
    ) {
        guard let offset = offsets[Qwen4GemvShape(rows: matrix.rows, columns: matrix.columns)] else {
            preconditionFailure("GEMV shape \(matrix.rows)x\(matrix.columns) was not registered")
        }
        encoder.setComputePipelineState(pipeline)
        table.setAddress(matrix.weight.address, index: 0)
        table.setAddress(matrix.scales.address, index: 1)
        table.setAddress(matrix.biases.address, index: 2)
        table.setAddress(input.address, index: 3)
        table.setAddress(output.address, index: 4)
        table.setAddress(constants.gpuAddress + UInt64(offset), index: 5)
        encoder.setArgumentTable(table)
        encoder.dispatchThreadgroups(
            threadgroupsPerGrid: MTLSize(
                width: (matrix.rows + Self.rowsPerThreadgroup - 1) / Self.rowsPerThreadgroup, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.threadsPerThreadgroup, height: 1, depth: 1))
    }
}
