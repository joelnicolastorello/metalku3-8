import Foundation
import Metal
import Testing

@testable import QwenFieldfareCore

struct Qwen4HyperConnectionKernelTests {
    static let shape = Qwen4HyperShape(hidden: 2560, streams: 4, lowrank: 320, epsilon: 1e-6, groupSize: 32)
    static let downRows = 324

    @Test func injectNormMatchesReference() throws {
        let fixture = try HyperFixture(seed: 7)
        let commandBuffer = try fixture.begin()
        let encoder = try #require(commandBuffer.makeComputeCommandEncoder())
        fixture.kernels.encodeInjectNorm(
            encoder: encoder, buffers: fixture.buffers, blockOutput: Qwen4BufferSlice(fixture.blockOutput),
            inject: Qwen4BufferSlice(fixture.injectInput), norm: Qwen4BufferSlice(fixture.norm))
        encoder.endEncoding()
        try fixture.finish(commandBuffer)

        let expected = fixture.reference.injectNorm(
            hyper: fixture.initialHyper, blockOutput: fixture.blockOutputValues, inject: fixture.injectValues)
        #expect(qwen4MaxRelativeError(fixture.read(fixture.hyper, count: expected.hyper.count), expected.hyper) < 1e-5)
        #expect(qwen4MaxRelativeError(fixture.read(fixture.normed, count: expected.normed.count), expected.normed) < 1e-4)
    }

    @Test func mixMatchesReference() throws {
        let fixture = try HyperFixture(seed: 11)
        let commandBuffer = try fixture.begin()
        let encoder = try #require(commandBuffer.makeComputeCommandEncoder())
        fixture.kernels.encodeInjectNorm(
            encoder: encoder, buffers: fixture.buffers, blockOutput: nil, inject: nil,
            norm: Qwen4BufferSlice(fixture.norm))
        Qwen4HyperConnectionKernels.dispatchBarrier(encoder)
        fixture.kernels.encodeMix(
            encoder: encoder, weights: fixture.weights, buffers: fixture.buffers, writesInject: true)
        encoder.endEncoding()
        try fixture.finish(commandBuffer)

        let normed = fixture.reference.injectNorm(
            hyper: fixture.initialHyper, blockOutput: nil, inject: nil
        ).normed
        let expected = fixture.reference.mix(normed: normed)
        #expect(qwen4MaxRelativeError(fixture.read(fixture.down, count: expected.down.count), expected.down) < 1e-3)
        #expect(qwen4MaxRelativeError(fixture.read(fixture.mixed, count: expected.mixed.count), expected.mixed) < 1e-3)
        #expect(qwen4MaxRelativeError(fixture.read(fixture.inject, count: 4), expected.inject) < 1e-4)
    }
}

struct Qwen4QuantizedHost {
    let rows: Int
    let columns: Int
    let groupSize: Int
    let bits: Int
    let packed: [UInt8]
    let scales: [UInt16]
    let biases: [UInt16]

    init(rows: Int, columns: Int, scale: Float, groupSize: Int, bits: Int = 4, generator: inout Qwen4SeededGenerator) {
        self.rows = rows
        self.columns = columns
        self.groupSize = groupSize
        self.bits = bits
        packed = (0..<(rows * columns * bits / 8)).map { _ in UInt8.random(in: 0...255, using: &generator) }
        let groups = rows * columns / groupSize
        scales = (0..<groups).map { _ in qwen4BFloat16(Float.random(in: 0.2...1, using: &generator) * scale) }
        biases = (0..<groups).map { _ in qwen4BFloat16(Float.random(in: -8...(-7), using: &generator) * scale) }
    }

    init(rows: Int, columns: Int, groupSize: Int, bits: Int = 4, packed: [UInt8], scales: [UInt16], biases: [UInt16]) {
        self.rows = rows
        self.columns = columns
        self.groupSize = groupSize
        self.bits = bits
        self.packed = packed
        self.scales = scales
        self.biases = biases
    }

    init(archive: Qwen4SafetensorsArchive, prefix: String, bits: Int = 4) throws {
        let info = try archive.info(prefix + ".weight")
        self.bits = bits
        rows = info.shape.dropLast().reduce(1, *)
        columns = info.shape.last! * 32 / bits
        groupSize = columns / (try archive.info(prefix + ".scales")).shape.last!
        packed = Array(try archive.bytes(prefix + ".weight"))
        scales = qwen4Halfwords(try archive.bytes(prefix + ".scales"))
        biases = qwen4Halfwords(try archive.bytes(prefix + ".biases"))
    }

    func value(row: Int, column: Int) -> Float {
        let q: Float
        if bits == 8 {
            q = Float(packed[row * columns + column])
        } else {
            let byte = packed[(row * columns + column) / 2]
            q = Float(column % 2 == 0 ? byte & 0xF : byte >> 4)
        }
        let group = (row * columns + column) / groupSize
        return qwen4Float(fromBFloat16: scales[group]) * q + qwen4Float(fromBFloat16: biases[group])
    }

    func multiply(_ input: [Float], rows range: Range<Int>? = nil) -> [Float] {
        (range ?? 0..<rows).map { row in
            var acc: Double = 0
            for column in 0..<columns {
                acc += Double(value(row: row, column: column)) * Double(input[column])
            }
            return Float(acc)
        }
    }
}

struct Qwen4HyperReference {
    let shape: Qwen4HyperShape
    let norm: [Float]
    let down: Qwen4QuantizedHost
    let up: Qwen4QuantizedHost

    func injectNorm(hyper: [Float], blockOutput: [Float]?, inject: [Float]?) -> (hyper: [Float], normed: [Float]) {
        var updated = hyper
        var normed = hyper
        for stream in 0..<shape.streams {
            let base = stream * shape.hidden
            if let blockOutput, let inject {
                for i in 0..<shape.hidden {
                    updated[base + i] += blockOutput[i] * inject[stream]
                }
            }
            var squares: Double = 0
            for i in 0..<shape.hidden {
                squares += Double(updated[base + i]) * Double(updated[base + i])
            }
            let inverse = Float(1 / (squares / Double(shape.hidden) + Double(shape.epsilon)).squareRoot())
            for i in 0..<shape.hidden {
                normed[base + i] = updated[base + i] * inverse * norm[base + i]
            }
        }
        return (updated, normed)
    }

    func mix(normed: [Float]) -> (down: [Float], mixed: [Float], inject: [Float]) {
        let downValues = down.multiply(normed)
        let streamScale = 1 / Float(shape.streams)
        let lowrank = downValues[0..<shape.lowrank].map { x -> Float in
            let scaled = x * streamScale
            return scaled / (1 + exp(-scaled))
        }
        let inject = (0..<shape.streams).map { 2 / (1 + exp(-downValues[shape.lowrank + $0] * streamScale)) }
        let gates = up.multiply(Array(lowrank))
        let mixed = (0..<shape.hidden).map { column -> Float in
            var total: Float = 0
            for stream in 0..<shape.streams {
                let row = stream * shape.hidden + column
                total += 1 / (1 + exp(-gates[row])) * normed[row]
            }
            return total * streamScale
        }
        return (downValues, mixed, inject)
    }
}

private final class HyperFixture {
    let context: Qwen4MetalContext
    let kernels: Qwen4HyperConnectionKernels
    let reference: Qwen4HyperReference
    let initialHyper: [Float]
    let blockOutputValues: [Float]
    let injectValues: [Float]
    let hyper: any MTLBuffer
    let normed: any MTLBuffer
    let down: any MTLBuffer
    let mixed: any MTLBuffer
    let inject: any MTLBuffer
    let blockOutput: any MTLBuffer
    let injectInput: any MTLBuffer
    let norm: any MTLBuffer
    let buffers: Qwen4HyperConnectionBuffers
    let weights: Qwen4HyperConnectionWeights
    let allocator: any MTL4CommandAllocator
    let event: any MTLSharedEvent

    init(seed: UInt64) throws {
        let shape = Qwen4HyperConnectionKernelTests.shape
        let hyperCount = shape.hidden * shape.streams
        var generator = Qwen4SeededGenerator(state: seed)
        context = try Qwen4MetalContext()
        kernels = try Qwen4HyperConnectionKernels(
            context: context, shape: shape, downRows: Qwen4HyperConnectionKernelTests.downRows)

        initialHyper = (0..<hyperCount).map { _ in Float.random(in: -3...3, using: &generator) }
        blockOutputValues = (0..<shape.hidden).map { _ in Float.random(in: -1...1, using: &generator) }
        injectValues = (0..<shape.streams).map { _ in Float.random(in: 0...2, using: &generator) }
        let normBits = (0..<hyperCount).map { _ in qwen4BFloat16(Float.random(in: 0.5...1.5, using: &generator)) }
        let downHost = Qwen4QuantizedHost(
            rows: Qwen4HyperConnectionKernelTests.downRows, columns: hyperCount, scale: 0.02, groupSize: shape.groupSize,
            generator: &generator)
        let upHost = Qwen4QuantizedHost(
            rows: hyperCount, columns: shape.lowrank, scale: 0.1, groupSize: shape.groupSize, generator: &generator)
        reference = Qwen4HyperReference(
            shape: shape, norm: normBits.map(qwen4Float(fromBFloat16:)), down: downHost, up: upHost)

        hyper = try Self.buffer(context, initialHyper, "hyper")
        normed = try context.makeResidentBuffer(length: hyperCount * 4, label: "normed")
        down = try context.makeResidentBuffer(length: Qwen4HyperConnectionKernelTests.downRows * 4, label: "down")
        mixed = try context.makeResidentBuffer(length: shape.hidden * 4, label: "mixed")
        inject = try context.makeResidentBuffer(length: shape.streams * 4, label: "inject")
        blockOutput = try Self.buffer(context, blockOutputValues, "blockOutput")
        injectInput = try Self.buffer(context, injectValues, "injectInput")
        norm = try Self.buffer(context, normBits, "norm")
        buffers = Qwen4HyperConnectionBuffers(
            hyper: Qwen4BufferSlice(hyper), normed: Qwen4BufferSlice(normed), down: Qwen4BufferSlice(down),
            mixed: Qwen4BufferSlice(mixed), inject: Qwen4BufferSlice(inject))
        weights = Qwen4HyperConnectionWeights(
            norm: Qwen4BufferSlice(norm),
            down: try Self.matrix(context, downHost, "down"),
            up: try Self.matrix(context, upHost, "up"))
        allocator = try #require(context.device.makeCommandAllocator())
        event = try #require(context.device.makeSharedEvent())
        context.commitResidency()
    }

    static func buffer<T>(_ context: Qwen4MetalContext, _ values: [T], _ label: String) throws -> any MTLBuffer {
        let buffer = try context.makeResidentBuffer(length: values.count * MemoryLayout<T>.stride, label: label)
        values.withUnsafeBytes { buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        return buffer
    }

    static func matrix(_ context: Qwen4MetalContext, _ host: Qwen4QuantizedHost, _ label: String) throws
        -> Qwen4QuantizedMatrix
    {
        Qwen4QuantizedMatrix(
            weight: Qwen4BufferSlice(try buffer(context, host.packed, label + ".weight")),
            scales: Qwen4BufferSlice(try buffer(context, host.scales, label + ".scales")),
            biases: Qwen4BufferSlice(try buffer(context, host.biases, label + ".biases")),
            rows: host.rows, columns: host.columns, groupSize: host.groupSize, bits: host.bits)
    }

    func begin() throws -> any MTL4CommandBuffer {
        let commandBuffer = try #require(context.device.makeCommandBuffer())
        commandBuffer.beginCommandBuffer(allocator: allocator)
        return commandBuffer
    }

    func finish(_ commandBuffer: any MTL4CommandBuffer) throws {
        commandBuffer.endCommandBuffer()
        context.queue.commit([commandBuffer])
        let target = event.signaledValue + 1
        context.queue.signalEvent(event, value: target)
        guard event.wait(untilSignaledValue: target, timeoutMS: 10_000) else {
            throw Qwen4MetalError.timedOut("the hyper-connection test")
        }
    }

    func read(_ buffer: any MTLBuffer, count: Int) -> [Float] {
        let pointer = buffer.contents().bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }
}
