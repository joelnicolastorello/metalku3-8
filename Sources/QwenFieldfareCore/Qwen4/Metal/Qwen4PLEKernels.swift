import Foundation
import Metal

public struct Qwen4PLEWeights {
    public let keyProjection: Qwen4QuantizedMatrix
    public let valueProjection: Qwen4QuantizedMatrix
    public let normKey: Qwen4BufferSlice
    public let normQuery: Qwen4BufferSlice
    public let normConv: Qwen4BufferSlice
    public let conv: Qwen4BufferSlice
    let tables: [(weight: UnsafeRawBufferPointer, scales: UnsafeRawBufferPointer, biases: UnsafeRawBufferPointer)]
    let tableColumns: Int
    let groupSize: Int
    let shardStarts: [Int]
    let headOffsets: [Int]

    public init(
        archive: Qwen4SafetensorsArchive, layer: Int, configuration: Qwen4TextConfiguration, headVocabSizes: [Int64],
        context: Qwen4MetalContext
    ) throws {
        let prefix = "model.layers.\(layer).ple"
        keyProjection = try archive.quantized(prefix + ".key_proj", context: context)
        valueProjection = try archive.quantized(prefix + ".value_proj", context: context)
        normKey = try archive.centeredNorm(prefix + ".norm_key.weight", context: context)
        normQuery = try archive.centeredNorm(prefix + ".norm_query.weight", context: context)
        normConv = try archive.centeredNorm(prefix + ".norm_conv.weight", context: context)
        conv = try archive.slice(prefix + ".conv1d.weight", dtype: "BF16", context: context)
        let shards = configuration.splitNgramParts
        let names =
            shards > 0
            ? (0..<shards).map { "shards.\($0)" } : (0..<configuration.ngramHeads).map { "\($0)" }
        tables = try names.map { name in
            let table = prefix + ".ple_embedding.ngram_embedding.\(name)"
            return (
                try archive.bytes(table + ".weight"), try archive.bytes(table + ".scales"),
                try archive.bytes(table + ".biases")
            )
        }
        let first = try archive.info(prefix + ".ple_embedding.ngram_embedding.\(names[0]).weight")
        let scales = try archive.info(prefix + ".ple_embedding.ngram_embedding.\(names[0]).scales")
        tableColumns = first.shape[1] * 8
        groupSize = tableColumns / scales.shape[1]
        var offsets: [Int] = []
        var running = 0
        for size in headVocabSizes {
            offsets.append(running)
            running += Int(size)
        }
        headOffsets = offsets
        if shards > 0 {
            let divisor = configuration.makeNgramVocabSizeDivisibleBy
            let total = (running + divisor - 1) / divisor * divisor
            let base = total / shards
            let remainder = total % shards
            var starts = [0]
            for index in 0..<shards {
                starts.append(starts[index] + base + (index < remainder ? 1 : 0))
            }
            shardStarts = starts
        } else {
            shardStarts = []
        }
    }

    func locate(head: Int, row: Int) -> (table: Int, row: Int) {
        guard !shardStarts.isEmpty else { return (head, row) }
        let global = headOffsets[head] + row
        var low = 0
        var high = shardStarts.count - 2
        while low < high {
            let middle = (low + high + 1) / 2
            if shardStarts[middle] <= global { low = middle } else { high = middle - 1 }
        }
        return (low, global - shardStarts[low])
    }

    public func gather(rows: [Int64], into destination: UnsafeMutablePointer<Float>) {
        let columns = tableColumns
        let groups = columns / groupSize
        for (head, row) in rows.enumerated() {
            let location = locate(head: head, row: Int(row))
            let table = tables[location.table]
            let rowIndex = location.row
            let packed = table.weight.baseAddress! + rowIndex * columns / 2
            for group in 0..<groups {
                let scaleBits = table.scales.loadUnaligned(fromByteOffset: (rowIndex * groups + group) * 2, as: UInt16.self)
                let biasBits = table.biases.loadUnaligned(fromByteOffset: (rowIndex * groups + group) * 2, as: UInt16.self)
                let scale = Float(bitPattern: UInt32(scaleBits) << 16)
                let bias = Float(bitPattern: UInt32(biasBits) << 16)
                for j in 0..<groupSize {
                    let column = group * groupSize + j
                    let byte = packed.load(fromByteOffset: column / 2, as: UInt8.self)
                    let q = column % 2 == 0 ? byte & 0xF : byte >> 4
                    destination[head * columns + column] = scale * Float(q) + bias
                }
            }
        }
    }
}

public struct Qwen4PLEState {
    public let conv: any MTLBuffer

    public init(context: Qwen4MetalContext, channels: Int, stateLength: Int) throws {
        conv = try context.makeResidentBuffer(length: channels * stateLength * 4, label: "qwen4.ple.conv")
    }

    public func reset() {
        memset(conv.contents(), 0, conv.length)
    }
}

public struct Qwen4PLEScratch {
    public let embedding: any MTLBuffer
    public let key: any MTLBuffer
    public let keyNormed: any MTLBuffer
    public let query: any MTLBuffer
    public let value: any MTLBuffer
    public let gated: any MTLBuffer
    public let convInput: any MTLBuffer

    public init(context: Qwen4MetalContext, hidden: Int, streams: Int, embedDim: Int) throws {
        embedding = try context.makeResidentBuffer(length: embedDim * 4, label: "qwen4.ple.embedding")
        key = try context.makeResidentBuffer(length: hidden * streams * 4, label: "qwen4.ple.key")
        keyNormed = try context.makeResidentBuffer(length: hidden * streams * 4, label: "qwen4.ple.keyNormed")
        query = try context.makeResidentBuffer(length: hidden * streams * 4, label: "qwen4.ple.query")
        value = try context.makeResidentBuffer(length: hidden * 4, label: "qwen4.ple.value")
        gated = try context.makeResidentBuffer(length: hidden * streams * 4, label: "qwen4.ple.gated")
        convInput = try context.makeResidentBuffer(length: hidden * streams * 4, label: "qwen4.ple.convInput")
    }
}

public final class Qwen4PLEKernels {
    let hidden: Int
    let streams: Int
    let stateLength: Int
    let gemv: Qwen4GemvKernel
    let hyper: Qwen4HyperConnectionKernels
    let gatePipeline: any MTLComputePipelineState
    let convPipeline: any MTLComputePipelineState
    let constants: any MTLBuffer
    let table: any MTL4ArgumentTable

    public init(context: Qwen4MetalContext, configuration: Qwen4TextConfiguration, hyper: Qwen4HyperConnectionKernels) throws {
        hidden = configuration.hiddenSize
        streams = configuration.hcCount
        stateLength = (configuration.pleConvKernelSize - 1) * configuration.ngramSize
        self.hyper = hyper
        gemv = try Qwen4GemvKernel(
            context: context,
            shapes: [
                Qwen4GemvShape(rows: hidden * streams, columns: configuration.pleEmbedDim, groupSize: configuration.groupSize),
                Qwen4GemvShape(rows: hidden, columns: configuration.pleEmbedDim, groupSize: configuration.groupSize),
            ])
        gatePipeline = try context.pipeline("qwen4_ple_gate")
        convPipeline = try context.pipeline("qwen4_ple_conv_add")
        constants = try context.makeResidentBuffer(length: 16, label: "qwen4.ple.constants")
        table = try context.makeArgumentTable(bindings: 6)
        let words = [UInt32(hidden), UInt32(streams), UInt32(stateLength), UInt32(configuration.ngramSize)]
        words.withUnsafeBytes { constants.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
    }

    public var convStateLength: Int { stateLength }

    public func encode(
        encoder: any MTL4ComputeCommandEncoder, weights: Qwen4PLEWeights, state: Qwen4PLEState, scratch: Qwen4PLEScratch,
        hyperBuffers: Qwen4HyperConnectionBuffers, blockOutput: Qwen4BufferSlice?, inject: Qwen4BufferSlice?
    ) {
        gemv.encode(
            encoder: encoder, matrix: weights.keyProjection, input: Qwen4BufferSlice(scratch.embedding),
            output: Qwen4BufferSlice(scratch.key))
        gemv.encode(
            encoder: encoder, matrix: weights.valueProjection, input: Qwen4BufferSlice(scratch.embedding),
            output: Qwen4BufferSlice(scratch.value))
        hyper.encodeInjectNorm(
            encoder: encoder, buffers: retarget(hyperBuffers, hyper: hyperBuffers.hyper, normed: scratch.query),
            blockOutput: blockOutput, inject: inject, norm: weights.normQuery)
        Qwen4HyperConnectionKernels.dispatchBarrier(encoder)

        hyper.encodeInjectNorm(
            encoder: encoder, buffers: retarget(hyperBuffers, hyper: Qwen4BufferSlice(scratch.key), normed: scratch.keyNormed),
            blockOutput: nil, inject: nil, norm: weights.normKey)
        Qwen4HyperConnectionKernels.dispatchBarrier(encoder)

        encoder.setComputePipelineState(gatePipeline)
        table.setAddress(scratch.keyNormed.gpuAddress, index: 0)
        table.setAddress(scratch.query.gpuAddress, index: 1)
        table.setAddress(scratch.value.gpuAddress, index: 2)
        table.setAddress(scratch.gated.gpuAddress, index: 3)
        table.setAddress(constants.gpuAddress, index: 4)
        encoder.setArgumentTable(table)
        encoder.dispatchThreadgroups(
            threadgroupsPerGrid: MTLSize(width: streams, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        Qwen4HyperConnectionKernels.dispatchBarrier(encoder)

        hyper.encodeInjectNorm(
            encoder: encoder,
            buffers: retarget(hyperBuffers, hyper: Qwen4BufferSlice(scratch.gated), normed: scratch.convInput),
            blockOutput: nil, inject: nil, norm: weights.normConv)
        Qwen4HyperConnectionKernels.dispatchBarrier(encoder)

        encoder.setComputePipelineState(convPipeline)
        table.setAddress(hyperBuffers.hyper.address, index: 0)
        table.setAddress(scratch.gated.gpuAddress, index: 1)
        table.setAddress(scratch.convInput.gpuAddress, index: 2)
        table.setAddress(state.conv.gpuAddress, index: 3)
        table.setAddress(weights.conv.address, index: 4)
        table.setAddress(constants.gpuAddress, index: 5)
        encoder.setArgumentTable(table)
        encoder.dispatchThreadgroups(
            threadgroupsPerGrid: MTLSize(width: hidden * streams / 256, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func retarget(_ buffers: Qwen4HyperConnectionBuffers, hyper: Qwen4BufferSlice, normed: any MTLBuffer)
        -> Qwen4HyperConnectionBuffers
    {
        Qwen4HyperConnectionBuffers(
            hyper: hyper, normed: Qwen4BufferSlice(normed), down: buffers.down, mixed: buffers.mixed,
            inject: buffers.inject)
    }
}
