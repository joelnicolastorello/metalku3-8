import Foundation
import Metal

public struct Qwen4QuantAddresses: Equatable, Sendable {
    public let weight: MTLGPUAddress
    public let scales: MTLGPUAddress
    public let biases: MTLGPUAddress

    public init(weight: MTLGPUAddress, scales: MTLGPUAddress, biases: MTLGPUAddress) {
        self.weight = weight
        self.scales = scales
        self.biases = biases
    }

    public init(_ matrix: Qwen4QuantizedMatrix) {
        self.init(weight: matrix.weight.address, scales: matrix.scales.address, biases: matrix.biases.address)
    }
}

public struct Qwen4ExpertLayout: Equatable, Sendable {
    public let weightBytes: Int
    public let groupBytes: Int

    public init(hidden: Int, intermediate: Int, groupSize: Int) {
        weightBytes = intermediate * hidden / 2
        groupBytes = intermediate * (hidden / groupSize) * 2
    }

    public var projectionBytes: Int { weightBytes + 2 * groupBytes }
    public var slotByteLength: Int { 3 * projectionBytes }
}

public struct Qwen4ExpertAddresses: Equatable, Sendable {
    public let gate: Qwen4QuantAddresses
    public let up: Qwen4QuantAddresses
    public let down: Qwen4QuantAddresses

    public init(gate: Qwen4QuantAddresses, up: Qwen4QuantAddresses, down: Qwen4QuantAddresses) {
        self.gate = gate
        self.up = up
        self.down = down
    }

    public init(slotAddress: MTLGPUAddress, layout: Qwen4ExpertLayout) {
        func projection(_ index: Int) -> Qwen4QuantAddresses {
            let base = slotAddress + UInt64(index * layout.projectionBytes)
            return Qwen4QuantAddresses(
                weight: base, scales: base + UInt64(layout.weightBytes),
                biases: base + UInt64(layout.weightBytes + layout.groupBytes))
        }
        self.init(gate: projection(0), up: projection(1), down: projection(2))
    }

    public init(stacked gate: Qwen4QuantizedMatrix, up: Qwen4QuantizedMatrix, down: Qwen4QuantizedMatrix, expert: Int, experts: Int) {
        func select(_ matrix: Qwen4QuantizedMatrix) -> Qwen4QuantAddresses {
            let rows = UInt64(matrix.rows / experts * expert)
            let groups = UInt64(matrix.columns / matrix.groupSize)
            return Qwen4QuantAddresses(
                weight: matrix.weight.address + rows * UInt64(matrix.columns / 2),
                scales: matrix.scales.address + rows * groups * 2,
                biases: matrix.biases.address + rows * groups * 2)
        }
        self.init(gate: select(gate), up: select(up), down: select(down))
    }
}

public final class Qwen4ExpertTable {
    static let entryBytes = 24
    let buffer: any MTLBuffer
    let routed: Int

    public init(context: Qwen4MetalContext, routed: Int, label: String) throws {
        self.routed = routed
        buffer = try context.makeResidentBuffer(length: (3 * (routed + 1) + 1) * Self.entryBytes, label: label)
    }

    public func setRouted(_ position: Int, _ expert: Qwen4ExpertAddresses) {
        precondition(position < routed)
        write(expert, at: position)
    }

    public func setShared(_ expert: Qwen4ExpertAddresses, gate: Qwen4QuantAddresses) {
        write(expert, at: routed)
        write(gate, entry: 3 * (routed + 1))
    }

    func write(_ expert: Qwen4ExpertAddresses, at position: Int) {
        write(expert.gate, entry: 3 * position)
        write(expert.up, entry: 3 * position + 1)
        write(expert.down, entry: 3 * position + 2)
    }

    func write(_ addresses: Qwen4QuantAddresses, entry: Int) {
        let words = [addresses.weight, addresses.scales, addresses.biases]
        words.withUnsafeBytes {
            buffer.contents().advanced(by: entry * Self.entryBytes).copyMemory(from: $0.baseAddress!, byteCount: $0.count)
        }
    }
}

public struct Qwen4MoeBuffers {
    public let input: Qwen4BufferSlice
    public let activations: Qwen4BufferSlice
    public let sharedCoefficient: Qwen4BufferSlice
    public let routingWeights: Qwen4BufferSlice
    public let output: Qwen4BufferSlice

    public init(
        input: Qwen4BufferSlice, activations: Qwen4BufferSlice, sharedCoefficient: Qwen4BufferSlice,
        routingWeights: Qwen4BufferSlice, output: Qwen4BufferSlice
    ) {
        self.input = input
        self.activations = activations
        self.sharedCoefficient = sharedCoefficient
        self.routingWeights = routingWeights
        self.output = output
    }
}

public final class Qwen4MoeKernels {
    static let threadsPerThreadgroup = 256
    static let rowsPerThreadgroup = 8

    let gateUp: any MTLComputePipelineState
    let downCombine: any MTLComputePipelineState
    let hidden: Int
    let intermediate: Int
    let routed: Int
    let constants: any MTLBuffer
    let table: any MTL4ArgumentTable

    public init(
        context: Qwen4MetalContext, hidden: Int, intermediate: Int, routed: Int, groupSize: Int, gateGroupSize: Int
    ) throws {
        precondition(hidden % 8 == 0 && intermediate % 8 == 0, "q4 rows are read 8 values per lane")
        precondition(hidden % groupSize == 0 && intermediate % groupSize == 0, "rows must hold whole groups")
        gateUp = try context.pipeline("qwen4_moe_gate_up")
        downCombine = try context.pipeline("qwen4_moe_down_combine")
        self.hidden = hidden
        self.intermediate = intermediate
        self.routed = routed
        constants = try context.makeResidentBuffer(length: 32, label: "qwen4.moe.constants")
        table = try context.makeArgumentTable(bindings: 6)
        let words = [UInt32(hidden), UInt32(intermediate), UInt32(routed), UInt32(groupSize), UInt32(gateGroupSize), 0, 0, 0]
        words.withUnsafeBytes { constants.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
    }

    public func activationCount() -> Int {
        (routed + 1) * intermediate
    }

    public func encode(encoder: any MTL4ComputeCommandEncoder, experts: Qwen4ExpertTable, buffers: Qwen4MoeBuffers) {
        encoder.setComputePipelineState(gateUp)
        table.setAddress(experts.buffer.gpuAddress, index: 0)
        table.setAddress(buffers.input.address, index: 1)
        table.setAddress(buffers.activations.address, index: 2)
        table.setAddress(buffers.sharedCoefficient.address, index: 3)
        table.setAddress(constants.gpuAddress, index: 4)
        encoder.setArgumentTable(table)
        let gateUpGroups = (routed + 1) * intermediate / Self.rowsPerThreadgroup + 1
        encoder.dispatchThreadgroups(
            threadgroupsPerGrid: MTLSize(width: gateUpGroups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.threadsPerThreadgroup, height: 1, depth: 1))
        Qwen4HyperConnectionKernels.dispatchBarrier(encoder)

        encoder.setComputePipelineState(downCombine)
        table.setAddress(experts.buffer.gpuAddress, index: 0)
        table.setAddress(buffers.activations.address, index: 1)
        table.setAddress(buffers.routingWeights.address, index: 2)
        table.setAddress(buffers.sharedCoefficient.address, index: 3)
        table.setAddress(buffers.output.address, index: 4)
        table.setAddress(constants.gpuAddress, index: 5)
        encoder.setArgumentTable(table)
        encoder.dispatchThreadgroups(
            threadgroupsPerGrid: MTLSize(width: hidden / Self.rowsPerThreadgroup, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.threadsPerThreadgroup, height: 1, depth: 1))
    }
}
