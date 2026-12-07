import Foundation
import Metal
import Testing

@testable import QwenFieldfareCore

struct Qwen4HyperConnectionKernelTests {
    static let shape = Qwen4HyperShape(hidden: 2048, streams: 4, lowrank: 256, epsilon: 1e-6)
    static let downRows = 260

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
        #expect(maxRelativeError(fixture.read(fixture.hyper, count: expected.hyper.count), expected.hyper) < 1e-5)
        #expect(maxRelativeError(fixture.read(fixture.normed, count: expected.normed.count), expected.normed) < 1e-4)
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
        #expect(maxRelativeError(fixture.read(fixture.down, count: expected.down.count), expected.down) < 1e-3)
        #expect(maxRelativeError(fixture.read(fixture.mixed, count: expected.mixed.count), expected.mixed) < 1e-3)
        #expect(maxRelativeError(fixture.read(fixture.inject, count: 4), expected.inject) < 1e-4)
    }
}

private func maxRelativeError(_ actual: [Float], _ expected: [Float]) -> Float {
    let scale = max(expected.map { abs($0) }.max() ?? 0, 1e-6)
    var worst: Float = 0
    for (a, e) in zip(actual, expected) {
        worst = max(worst, abs(a - e) / scale)
    }
    return actual.count == expected.count ? worst : .infinity
}

private struct SeededGenerator: RandomNumberGenerator {
    var state: UInt64

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

private func bfloat16(_ value: Float) -> UInt16 {
    UInt16(truncatingIfNeeded: value.bitPattern >> 16)
}

private func float(fromBFloat16 bits: UInt16) -> Float {
    Float(bitPattern: UInt32(bits) << 16)
}

private struct QuantizedHost {
    let rows: Int
    let columns: Int
    let packed: [UInt8]
    let scales: [UInt16]
    let biases: [UInt16]

    init(rows: Int, columns: Int, scale: Float, generator: inout SeededGenerator) {
        self.rows = rows
        self.columns = columns
        packed = (0..<(rows * columns / 2)).map { _ in UInt8.random(in: 0...255, using: &generator) }
        let groups = rows * columns / 64
        scales = (0..<groups).map { _ in bfloat16(Float.random(in: 0.2...1, using: &generator) * scale) }
        biases = (0..<groups).map { _ in bfloat16(Float.random(in: -8...(-7), using: &generator) * scale) }
    }

    func value(row: Int, column: Int) -> Float {
        let byte = packed[(row * columns + column) / 2]
        let q = Float(column % 2 == 0 ? byte & 0xF : byte >> 4)
        let group = (row * columns + column) / 64
        return float(fromBFloat16: scales[group]) * q + float(fromBFloat16: biases[group])
    }

    func multiply(_ input: [Float]) -> [Float] {
        (0..<rows).map { row in
            var acc: Double = 0
            for column in 0..<columns {
                acc += Double(value(row: row, column: column)) * Double(input[column])
            }
            return Float(acc)
        }
    }
}

private struct HyperReference {
    let shape: Qwen4HyperShape
    let norm: [Float]
    let down: QuantizedHost
    let up: QuantizedHost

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
    let reference: HyperReference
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
        var generator = SeededGenerator(state: seed)
        context = try Qwen4MetalContext()
        kernels = try Qwen4HyperConnectionKernels(
            context: context, shape: shape, downRows: Qwen4HyperConnectionKernelTests.downRows)

        initialHyper = (0..<hyperCount).map { _ in Float.random(in: -3...3, using: &generator) }
        blockOutputValues = (0..<shape.hidden).map { _ in Float.random(in: -1...1, using: &generator) }
        injectValues = (0..<shape.streams).map { _ in Float.random(in: 0...2, using: &generator) }
        let normBits = (0..<hyperCount).map { _ in bfloat16(Float.random(in: 0.5...1.5, using: &generator)) }
        let downHost = QuantizedHost(
            rows: Qwen4HyperConnectionKernelTests.downRows, columns: hyperCount, scale: 0.02, generator: &generator)
        let upHost = QuantizedHost(rows: hyperCount, columns: shape.lowrank, scale: 0.1, generator: &generator)
        reference = HyperReference(
            shape: shape, norm: normBits.map(float(fromBFloat16:)), down: downHost, up: upHost)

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

    static func matrix(_ context: Qwen4MetalContext, _ host: QuantizedHost, _ label: String) throws
        -> Qwen4QuantizedMatrix
    {
        Qwen4QuantizedMatrix(
            weight: Qwen4BufferSlice(try buffer(context, host.packed, label + ".weight")),
            scales: Qwen4BufferSlice(try buffer(context, host.scales, label + ".scales")),
            biases: Qwen4BufferSlice(try buffer(context, host.biases, label + ".biases")),
            rows: host.rows, columns: host.columns)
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
