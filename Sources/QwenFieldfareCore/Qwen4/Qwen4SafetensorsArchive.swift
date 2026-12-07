import Darwin
import Foundation
import Metal

public enum Qwen4ArchiveError: Error, LocalizedError, Equatable {
    case unreadableIndex(String)
    case unreadableShard(String)
    case malformedHeader(String)
    case missingTensor(String)
    case unexpectedType(tensor: String, expected: String, found: String)
    case bufferUnavailable(String)

    public var errorDescription: String? {
        switch self {
        case .unreadableIndex(let path):
            return "The tensor index at \(path) could not be read."
        case .unreadableShard(let path):
            return "The weight file \(path) could not be mapped."
        case .malformedHeader(let path):
            return "The weight file \(path) has a malformed header."
        case .missingTensor(let name):
            return "The checkpoint has no tensor named \(name)."
        case .unexpectedType(let tensor, let expected, let found):
            return "The tensor \(tensor) is \(found), expected \(expected)."
        case .bufferUnavailable(let name):
            return "Metal could not wrap the tensor \(name) without copying."
        }
    }
}

public struct Qwen4TensorInfo: Sendable, Equatable {
    public let name: String
    public let dtype: String
    public let shape: [Int]
    public let shard: Int
    public let fileOffset: Int
    public let byteCount: Int
}

public struct Qwen4FileRange: Sendable {
    public let descriptor: Int32
    public let fileOffset: Int
    public let byteCount: Int

    public func read(byteOffset: Int, count: Int, into address: UInt) throws {
        precondition(byteOffset + count <= byteCount)
        guard let destination = UnsafeMutableRawPointer(bitPattern: address) else { return }
        var done = 0
        while done < count {
            let result = pread(descriptor, destination + done, count - done, off_t(fileOffset + byteOffset + done))
            if result < 0 && errno == EINTR {
                continue
            }
            guard result > 0 else { throw Qwen4ArchiveError.unreadableShard("descriptor \(descriptor)") }
            done += result
        }
    }
}

public final class Qwen4SafetensorsArchive {
    final class MappedShard {
        let path: String
        let descriptor: Int32
        let base: UnsafeMutableRawPointer
        let length: Int

        init(path: String) throws {
            let descriptor = open(path, O_RDONLY)
            guard descriptor >= 0 else { throw Qwen4ArchiveError.unreadableShard(path) }
            var status = stat()
            guard fstat(descriptor, &status) == 0, status.st_size > 8 else {
                close(descriptor)
                throw Qwen4ArchiveError.unreadableShard(path)
            }
            let length = Int(status.st_size)
            guard let base = mmap(nil, length, PROT_READ, MAP_SHARED, descriptor, 0), base != MAP_FAILED else {
                close(descriptor)
                throw Qwen4ArchiveError.unreadableShard(path)
            }
            madvise(base, length, MADV_RANDOM)
            self.path = path
            self.descriptor = descriptor
            self.base = base
            self.length = length
        }

        deinit {
            munmap(base, length)
            close(descriptor)
        }
    }

    struct RawEntry: Decodable {
        let dtype: String
        let shape: [Int]
        let dataOffsets: [Int]

        enum CodingKeys: String, CodingKey {
            case dtype
            case shape
            case dataOffsets = "data_offsets"
        }
    }

    struct RawIndex: Decodable {
        let weightMap: [String: String]

        enum CodingKeys: String, CodingKey {
            case weightMap = "weight_map"
        }
    }

    let shards: [MappedShard]
    public let tensors: [String: Qwen4TensorInfo]

    public init(modelDirectory: URL) throws {
        let indexURL = modelDirectory.appendingPathComponent("model.safetensors.index.json")
        guard let data = try? Data(contentsOf: indexURL),
            let index = try? JSONDecoder().decode(RawIndex.self, from: data)
        else {
            throw Qwen4ArchiveError.unreadableIndex(indexURL.path)
        }
        let shardNames = Array(Set(index.weightMap.values)).sorted()
        var shards: [MappedShard] = []
        var tensors: [String: Qwen4TensorInfo] = [:]
        for (shardIndex, shardName) in shardNames.enumerated() {
            let shard = try MappedShard(path: modelDirectory.appendingPathComponent(shardName).path)
            for (rawName, entry) in try Self.header(of: shard) {
                guard let name = Self.textName(rawName) else { continue }
                tensors[name] = Qwen4TensorInfo(
                    name: name, dtype: entry.dtype, shape: entry.shape, shard: shardIndex,
                    fileOffset: entry.dataOffsets[0], byteCount: entry.dataOffsets[1] - entry.dataOffsets[0])
            }
            shards.append(shard)
        }
        self.shards = shards
        self.tensors = tensors
    }

    static func textName(_ name: String) -> String? {
        let prefix = "language_model."
        if name.hasPrefix(prefix) { return String(name.dropFirst(prefix.count)) }
        return name.hasPrefix("vision_tower.") ? nil : name
    }

    static func header(of shard: MappedShard) throws -> [String: RawEntry] {
        let headerLength = Int(shard.base.loadUnaligned(as: UInt64.self).littleEndian)
        guard headerLength > 0, 8 + headerLength <= shard.length else {
            throw Qwen4ArchiveError.malformedHeader(shard.path)
        }
        let json = Data(bytesNoCopy: shard.base + 8, count: headerLength, deallocator: .none)
        guard let object = try? JSONSerialization.jsonObject(with: json) as? [String: Any] else {
            throw Qwen4ArchiveError.malformedHeader(shard.path)
        }
        var entries: [String: RawEntry] = [:]
        let decoder = JSONDecoder()
        for (name, value) in object where name != "__metadata__" {
            guard let raw = try? JSONSerialization.data(withJSONObject: value),
                let entry = try? decoder.decode(RawEntry.self, from: raw),
                entry.dataOffsets.count == 2
            else {
                throw Qwen4ArchiveError.malformedHeader(shard.path)
            }
            entries[name] = RawEntry(
                dtype: entry.dtype, shape: entry.shape,
                dataOffsets: entry.dataOffsets.map { $0 + 8 + headerLength })
        }
        return entries
    }

    public func info(_ name: String) throws -> Qwen4TensorInfo {
        guard let info = tensors[name] else { throw Qwen4ArchiveError.missingTensor(name) }
        return info
    }

    public func bytes(_ name: String) throws -> UnsafeRawBufferPointer {
        let info = try info(name)
        return UnsafeRawBufferPointer(start: shards[info.shard].base + info.fileOffset, count: info.byteCount)
    }

    public func location(_ name: String) throws -> Qwen4FileRange {
        let info = try info(name)
        return Qwen4FileRange(
            descriptor: shards[info.shard].descriptor, fileOffset: info.fileOffset, byteCount: info.byteCount)
    }

    public func slice(_ name: String, dtype: String, context: Qwen4MetalContext) throws -> Qwen4BufferSlice {
        try alignedCopy(name, dtype: dtype, context: context)
    }

    public func centeredNorm(_ name: String, context: Qwen4MetalContext) throws -> Qwen4BufferSlice {
        let source = try slice(name, dtype: "BF16", context: context)
        let count = try info(name).byteCount / 2
        let words = (source.buffer.contents() + source.offset).bindMemory(to: UInt16.self, capacity: count)
        for index in 0..<count {
            let value = Float(bitPattern: UInt32(words[index]) << 16) + 1
            let bits = value.bitPattern
            words[index] = UInt16(truncatingIfNeeded: (bits &+ 0x7FFF &+ ((bits >> 16) & 1)) >> 16)
        }
        return source
    }

    public func alignedCopy(_ name: String, dtype: String, context: Qwen4MetalContext) throws -> Qwen4BufferSlice {
        let info = try info(name)
        guard info.dtype == dtype else {
            throw Qwen4ArchiveError.unexpectedType(tensor: name, expected: dtype, found: info.dtype)
        }
        let buffer = try context.makeResidentBuffer(length: info.byteCount, label: name)
        try location(name).read(byteOffset: 0, count: info.byteCount, into: UInt(bitPattern: buffer.contents()))
        return Qwen4BufferSlice(buffer)
    }

    public func quantizedConcatenated(_ prefixes: [String], context: Qwen4MetalContext) throws -> Qwen4QuantizedMatrix {
        let weights = try prefixes.map { try info($0 + ".weight") }
        let scales = try prefixes.map { try info($0 + ".scales") }
        let columns = weights[0].shape.last! * 8
        let groups = scales[0].shape.last!
        for index in prefixes.indices
        where weights[index].shape.last! * 8 != columns || scales[index].shape.last! != groups {
            throw Qwen4ArchiveError.unexpectedType(tensor: prefixes[index], expected: "\(columns) columns", found: "mismatch")
        }
        func joined(_ suffix: String, _ infos: [Qwen4TensorInfo]) throws -> Qwen4BufferSlice {
            let buffer = try context.makeResidentBuffer(length: infos.reduce(0) { $0 + $1.byteCount }, label: prefixes[0] + suffix)
            var cursor = 0
            for (index, info) in infos.enumerated() {
                try location(prefixes[index] + suffix).read(
                    byteOffset: 0, count: info.byteCount, into: UInt(bitPattern: buffer.contents()) + UInt(cursor))
                cursor += info.byteCount
            }
            return Qwen4BufferSlice(buffer)
        }
        return Qwen4QuantizedMatrix(
            weight: try joined(".weight", weights), scales: try joined(".scales", scales),
            biases: try joined(".biases", try prefixes.map { try info($0 + ".biases") }),
            rows: weights.reduce(0) { $0 + $1.shape.dropLast().reduce(1, *) }, columns: columns,
            groupSize: columns / groups)
    }

    public func quantized(_ prefix: String, bits: Int = 4, context: Qwen4MetalContext) throws -> Qwen4QuantizedMatrix {
        let weight = try info(prefix + ".weight")
        let scales = try info(prefix + ".scales")
        let columns = weight.shape.last! * 32 / bits
        return Qwen4QuantizedMatrix(
            weight: try alignedCopy(prefix + ".weight", dtype: "U32", context: context),
            scales: try slice(prefix + ".scales", dtype: "BF16", context: context),
            biases: try slice(prefix + ".biases", dtype: "BF16", context: context),
            rows: weight.shape.dropLast().reduce(1, *), columns: columns, groupSize: columns / scales.shape.last!,
            bits: bits)
    }
}
