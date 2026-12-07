import Foundation
import Metal
import Testing

@testable import QwenFieldfareCore

final class Qwen4GPUHarness {
    let context: Qwen4MetalContext
    let allocator: any MTL4CommandAllocator
    let event: any MTLSharedEvent

    init() throws {
        context = try Qwen4MetalContext()
        allocator = try #require(context.device.makeCommandAllocator())
        event = try #require(context.device.makeSharedEvent())
    }

    func buffer<T>(_ values: [T], _ label: String) throws -> any MTLBuffer {
        let buffer = try context.makeResidentBuffer(length: values.count * MemoryLayout<T>.stride, label: label)
        values.withUnsafeBytes { buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        return buffer
    }

    func empty(_ count: Int, _ label: String) throws -> any MTLBuffer {
        try context.makeResidentBuffer(length: count * 4, label: label)
    }

    func run(_ encode: (any MTL4ComputeCommandEncoder) -> Void) throws {
        context.commitResidency()
        allocator.reset()
        let commandBuffer = try #require(context.device.makeCommandBuffer())
        commandBuffer.beginCommandBuffer(allocator: allocator)
        let encoder = try #require(commandBuffer.makeComputeCommandEncoder())
        encode(encoder)
        encoder.endEncoding()
        commandBuffer.endCommandBuffer()
        context.queue.commit([commandBuffer])
        let target = event.signaledValue + 1
        context.queue.signalEvent(event, value: target)
        guard event.wait(untilSignaledValue: target, timeoutMS: 10_000) else {
            throw Qwen4MetalError.timedOut("a test command buffer")
        }
    }

    func read<T>(_ buffer: any MTLBuffer, count: Int, as type: T.Type = Float.self) -> [T] {
        let pointer = buffer.contents().bindMemory(to: T.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }
}

struct Qwen4SeededGenerator: RandomNumberGenerator {
    var state: UInt64

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

func qwen4BFloat16(_ value: Float) -> UInt16 {
    UInt16(truncatingIfNeeded: value.bitPattern >> 16)
}

func qwen4CenteredNorm(_ bits: UInt16) -> Float {
    let bits32 = (Float(bitPattern: UInt32(bits) << 16) + 1).bitPattern
    return Float(bitPattern: UInt32(UInt16(truncatingIfNeeded: (bits32 &+ 0x7FFF &+ ((bits32 >> 16) & 1)) >> 16)) << 16)
}

func qwen4Float(fromBFloat16 bits: UInt16) -> Float {
    Float(bitPattern: UInt32(bits) << 16)
}

func qwen4MaxRelativeError(_ actual: [Float], _ expected: [Float]) -> Float {
    let scale = max(expected.map { abs($0) }.max() ?? 0, 1e-6)
    var worst: Float = 0
    for (a, e) in zip(actual, expected) {
        worst = max(worst, abs(a - e) / scale)
    }
    return actual.count == expected.count ? worst : .infinity
}

func qwen4Halfwords(_ raw: UnsafeRawBufferPointer) -> [UInt16] {
    (0..<(raw.count / 2)).map { raw.loadUnaligned(fromByteOffset: $0 * 2, as: UInt16.self) }
}

enum Qwen4LocalModel {
    static let directory = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("models/Qwen3.8-Flash-Next-4bit")

    static var isAvailable: Bool {
        FileManager.default.fileExists(atPath: directory.appendingPathComponent("model.safetensors.index.json").path)
    }
}
