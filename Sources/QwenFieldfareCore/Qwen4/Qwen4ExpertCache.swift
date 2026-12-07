import Foundation
import Metal
import Synchronization

public struct Qwen4ExpertCacheStatistics: Sendable, Equatable {
    public var hits = 0
    public var misses = 0
}

public final class Qwen4ExpertCache {
    let archive: Qwen4SafetensorsArchive
    let arena: any MTLBuffer
    let capacity: Int
    let expertsPerLayer: Int
    let layout: Qwen4ExpertLayout
    var slotOfKey: [Int: Int] = [:]
    var keyOfSlot: [Int]
    var lastUse: [UInt64]
    var clock: UInt64 = 0
    public private(set) var statistics = Qwen4ExpertCacheStatistics()

    public init(
        context: Qwen4MetalContext, archive: Qwen4SafetensorsArchive, capacity: Int, expertsPerLayer: Int,
        layout: Qwen4ExpertLayout
    ) throws {
        self.layout = layout
        self.archive = archive
        self.capacity = capacity
        self.expertsPerLayer = expertsPerLayer
        arena = try context.makeResidentBuffer(
            length: capacity * layout.slotByteLength, label: "qwen4.experts.arena")
        keyOfSlot = Array(repeating: -1, count: capacity)
        lastUse = Array(repeating: 0, count: capacity)
    }

    public func acquire(layer: Int, experts: [Int]) throws -> [Qwen4ExpertAddresses] {
        clock += 1
        var slots = [Int](repeating: -1, count: experts.count)
        for (position, expert) in experts.enumerated() {
            if let slot = slotOfKey[layer * expertsPerLayer + expert] {
                slots[position] = slot
                lastUse[slot] = clock
                statistics.hits += 1
            }
        }
        var misses: [(slot: Int, expert: Int)] = []
        for (position, expert) in experts.enumerated() where slots[position] < 0 {
            let slot = claim(key: layer * expertsPerLayer + expert, protecting: slots)
            slots[position] = slot
            misses.append((slot, expert))
            statistics.misses += 1
        }
        if !misses.isEmpty {
            try fill(layer: layer, misses: misses)
        }
        return slots.map { Qwen4ExpertAddresses(slotAddress: arena.gpuAddress + UInt64($0 * layout.slotByteLength), layout: layout) }
    }

    func claim(key: Int, protecting protected: [Int]) -> Int {
        var victim = -1
        for slot in lastUse.indices where !protected.contains(slot) && (victim < 0 || lastUse[slot] < lastUse[victim]) {
            victim = slot
        }
        if keyOfSlot[victim] >= 0 {
            slotOfKey[keyOfSlot[victim]] = nil
        }
        keyOfSlot[victim] = key
        slotOfKey[key] = victim
        lastUse[victim] = clock
        return victim
    }

    func fill(layer: Int, misses: [(slot: Int, expert: Int)]) throws {
        let prefix = "model.layers.\(layer).mlp.switch_mlp."
        var parts: [(range: Qwen4FileRange, bytes: Int)] = []
        for projection in ["gate_proj", "up_proj", "down_proj"] {
            let name = prefix + projection
            parts.append((try archive.location(name + ".weight"), layout.weightBytes))
            parts.append((try archive.location(name + ".scales"), layout.groupBytes))
            parts.append((try archive.location(name + ".biases"), layout.groupBytes))
        }
        var offsets: [Int] = []
        var running = 0
        for part in parts {
            offsets.append(running)
            running += part.bytes
        }
        let base = UInt(bitPattern: arena.contents())
        let partList = parts
        let offsetList = offsets
        let slotBytes = layout.slotByteLength
        let failures = Qwen4FailureBox()
        DispatchQueue.concurrentPerform(iterations: misses.count * partList.count) { index in
            let miss = misses[index / partList.count]
            let part = index % partList.count
            let destination = base + UInt(miss.slot * slotBytes + offsetList[part])
            do {
                try partList[part].range.read(
                    byteOffset: miss.expert * partList[part].bytes, count: partList[part].bytes, into: destination)
            } catch {
                failures.record(error)
            }
        }
        if let error = failures.first {
            throw error
        }
    }
}

final class Qwen4FailureBox: Sendable {
    let storage = Mutex<(any Error)?>(nil)

    func record(_ error: any Error) {
        storage.withLock { if $0 == nil { $0 = error } }
    }

    var first: (any Error)? {
        storage.withLock { $0 }
    }
}
