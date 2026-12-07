import Accelerate
import Foundation
import Metal

public struct Qwen4RunnerOptions: Sendable {
    public var maxPositions: Int
    public var expertCacheSlots: Int
    public var maxLayers: Int?

    public init(maxPositions: Int = 2048, expertCacheSlots: Int = 1536, maxLayers: Int? = nil) {
        self.maxPositions = maxPositions
        self.expertCacheSlots = expertCacheSlots
        self.maxLayers = maxLayers
    }
}

public struct Qwen4RunnerStatistics: Sendable {
    public var tokens = 0
    public var seconds: Double = 0
    public var expertHits = 0
    public var expertMisses = 0
    public var expertSeconds: Double = 0
    public var gpuWaitSeconds: Double = 0
}

public final class Qwen4Runner {
    enum Mixer {
        case deltaNet(Qwen4DeltaNetWeights, Qwen4DeltaNetState)
        case attention(Qwen4AttentionWeights, Qwen4AttentionCache)
    }

    struct Layer {
        let attentionHyper: Qwen4HyperConnectionWeights
        let mlpHyper: Qwen4HyperConnectionWeights
        let mixer: Mixer
        let routerGate: Qwen4QuantizedMatrix
        let sharedExpert: Qwen4ExpertAddresses
        let sharedGate: Qwen4QuantAddresses
    }

    public let configuration: Qwen4TextConfiguration
    let context: Qwen4MetalContext
    let archive: Qwen4SafetensorsArchive
    let options: Qwen4RunnerOptions
    let layers: [Layer]
    let hyper: Qwen4HyperConnectionKernels
    let mixerHyper: Qwen4HyperConnectionKernels
    let router: Qwen4RouterKernels
    let moe: Qwen4MoeKernels
    let deltaNet: Qwen4DeltaNetKernels
    let attention: Qwen4AttentionKernels
    let ple: Qwen4PLEKernels
    let pleLayer: Int
    let pleWeights: Qwen4PLEWeights
    let pleState: Qwen4PLEState
    let pleScratch: Qwen4PLEScratch
    let hasher: Qwen4NGramHasher
    var history: Qwen4NGramHistory
    let finalHyper: Qwen4HyperConnectionWeights
    let lmHead: Qwen4QuantizedMatrix
    let lmHeadKernel: Qwen4GemvKernel
    let embedding: (weight: UnsafeRawBufferPointer, scales: UnsafeRawBufferPointer, biases: UnsafeRawBufferPointer)
    let embeddingGroupSize: Int
    let hyperBuffers: Qwen4HyperConnectionBuffers
    let blockOutput: any MTLBuffer
    let routerBuffers: Qwen4RouterBuffers
    let moeBuffers: Qwen4MoeBuffers
    let expertTable: Qwen4ExpertTable
    let experts: Qwen4ExpertCache
    let deltaNetScratch: Qwen4DeltaNetScratch
    let attentionScratch: Qwen4AttentionScratch
    let step: Qwen4StepState
    let logits: any MTLBuffer
    let allocator: any MTL4CommandAllocator
    let event: any MTLSharedEvent
    var position = 0
    public private(set) var statistics = Qwen4RunnerStatistics()
    public var onLayer: ((Int, UnsafeBufferPointer<Float>) -> Void)?
    public var onLogits: ((UnsafeBufferPointer<Float>) -> Void)?

    public init(modelDirectory: URL, options: Qwen4RunnerOptions = Qwen4RunnerOptions()) throws {
        let configuration = try Qwen4ModelConfiguration.load(modelDirectory: modelDirectory.path).text
        let context = try Qwen4MetalContext()
        let archive = try Qwen4SafetensorsArchive(modelDirectory: modelDirectory)
        let hidden = configuration.hiddenSize
        let streams = configuration.hcCount
        let routed = configuration.numExpertsPerTok
        self.configuration = configuration
        self.context = context
        self.archive = archive
        self.options = options

        let shape = Qwen4HyperShape(configuration: configuration)
        hyper = try Qwen4HyperConnectionKernels(context: context, shape: shape, downRows: shape.lowrank + streams)
        mixerHyper = try Qwen4HyperConnectionKernels(context: context, shape: shape, downRows: shape.lowrank)
        let gateScales = try archive.info("model.layers.0.mlp.gate.scales")
        let gateGroupSize = hidden / gateScales.shape.last!
        router = try Qwen4RouterKernels(
            context: context, experts: configuration.numExperts, columns: hidden, topK: routed,
            groupSize: gateGroupSize)
        moe = try Qwen4MoeKernels(
            context: context, hidden: hidden, intermediate: configuration.moeIntermediateSize, routed: routed,
            groupSize: configuration.groupSize, gateGroupSize: gateGroupSize)
        let deltaShape = Qwen4DeltaNetShape(configuration: configuration)
        deltaNet = try Qwen4DeltaNetKernels(context: context, shape: deltaShape)
        let attentionShape = Qwen4AttentionShape(configuration: configuration, maxPositions: options.maxPositions)
        attention = try Qwen4AttentionKernels(context: context, shape: attentionShape)
        ple = try Qwen4PLEKernels(context: context, configuration: configuration, hyper: hyper)

        func hyperWeights(_ prefix: String) throws -> Qwen4HyperConnectionWeights {
            let injects = archive.tensors[prefix + ".block_inject_weight.weight"] != nil
            return Qwen4HyperConnectionWeights(
                norm: try archive.centeredNorm(prefix + ".hc_norm.weight", context: context),
                down: injects
                    ? try archive.quantizedConcatenated(
                        [prefix + ".input_mix_weight_down", prefix + ".block_inject_weight"], context: context)
                    : try archive.quantized(prefix + ".input_mix_weight_down", context: context),
                up: try archive.quantized(prefix + ".input_mix_weight_up", context: context))
        }
        var layers: [Layer] = []
        for (index, type) in configuration.layerTypes.enumerated().prefix(options.maxLayers ?? configuration.layerTypes.count) {
            let prefix = "model.layers.\(index)"
            let mixer: Mixer
            switch type {
            case .linearAttention:
                let state = try Qwen4DeltaNetState(context: context, shape: deltaShape, label: prefix)
                mixer = .deltaNet(try Qwen4DeltaNetWeights(archive: archive, layer: index, context: context), state)
            case .fullAttention:
                let cache = try Qwen4AttentionCache(context: context, shape: attentionShape, label: prefix)
                mixer = .attention(try Qwen4AttentionWeights(archive: archive, layer: index, context: context), cache)
            }
            let shared = try ["gate_proj", "up_proj", "down_proj"].map {
                Qwen4QuantAddresses(try archive.quantized(prefix + ".mlp.shared_expert." + $0, context: context))
            }
            layers.append(
                Layer(
                    attentionHyper: try hyperWeights(prefix + ".attn_hyper_connection"),
                    mlpHyper: try hyperWeights(prefix + ".mlp_hyper_connection"),
                    mixer: mixer,
                    routerGate: try archive.quantized(prefix + ".mlp.gate", bits: 8, context: context),
                    sharedExpert: Qwen4ExpertAddresses(gate: shared[0], up: shared[1], down: shared[2]),
                    sharedGate: Qwen4QuantAddresses(
                        try archive.quantized(prefix + ".mlp.shared_expert_gate", bits: 8, context: context))))
        }
        self.layers = layers

        guard let pleIndex = configuration.pleLayerIds.first.map({ $0 - 1 }) else {
            throw Qwen4ConfigurationError.unsupportedValue(field: "ple_layer_ids", expected: "one layer", found: "none")
        }
        pleLayer = pleIndex
        let hasher = Qwen4NGramHasher(configuration: configuration, pleLayerIndex: 0)
        pleWeights = try Qwen4PLEWeights(
            archive: archive, layer: pleIndex, configuration: configuration, headVocabSizes: hasher.headVocabSizes,
            context: context)
        pleState = try Qwen4PLEState(
            context: context, channels: hidden * streams, stateLength: ple.convStateLength)
        pleScratch = try Qwen4PLEScratch(
            context: context, hidden: hidden, streams: streams, embedDim: configuration.pleEmbedDim)
        self.hasher = hasher
        history = hasher.makeHistory()

        finalHyper = try hyperWeights("model.hyper_connection_mixer")
        lmHead = try archive.quantized("lm_head", context: context)
        lmHeadKernel = try Qwen4GemvKernel(
            context: context, shapes: [Qwen4GemvShape(rows: lmHead.rows, columns: lmHead.columns, groupSize: lmHead.groupSize)])
        embedding = (
            try archive.bytes("model.embed_tokens.weight"), try archive.bytes("model.embed_tokens.scales"),
            try archive.bytes("model.embed_tokens.biases")
        )

        embeddingGroupSize = hidden / (try archive.info("model.embed_tokens.scales")).shape.last!
        hyperBuffers = Qwen4HyperConnectionBuffers(
            hyper: Qwen4BufferSlice(try context.makeResidentBuffer(length: hidden * streams * 4, label: "qwen4.hyper")),
            normed: Qwen4BufferSlice(try context.makeResidentBuffer(length: hidden * streams * 4, label: "qwen4.normed")),
            down: Qwen4BufferSlice(try context.makeResidentBuffer(length: (shape.lowrank + streams) * 4, label: "qwen4.down")),
            mixed: Qwen4BufferSlice(try context.makeResidentBuffer(length: hidden * 4, label: "qwen4.mixed")),
            inject: Qwen4BufferSlice(try context.makeResidentBuffer(length: streams * 4, label: "qwen4.inject")))
        blockOutput = try context.makeResidentBuffer(length: hidden * 4, label: "qwen4.blockOutput")
        let routingWeights = try context.makeResidentBuffer(length: routed * 4, label: "qwen4.routingWeights")
        routerBuffers = Qwen4RouterBuffers(
            input: hyperBuffers.mixed,
            logits: Qwen4BufferSlice(try context.makeResidentBuffer(length: configuration.numExperts * 4, label: "qwen4.routerLogits")),
            indices: Qwen4BufferSlice(try context.makeResidentBuffer(length: routed * 4, label: "qwen4.routerIndices")),
            weights: Qwen4BufferSlice(routingWeights))
        moeBuffers = Qwen4MoeBuffers(
            input: hyperBuffers.mixed,
            activations: Qwen4BufferSlice(try context.makeResidentBuffer(length: moe.activationCount() * 4, label: "qwen4.moeActivations")),
            sharedCoefficient: Qwen4BufferSlice(try context.makeResidentBuffer(length: 4, label: "qwen4.sharedCoefficient")),
            routingWeights: Qwen4BufferSlice(routingWeights),
            output: Qwen4BufferSlice(try context.makeResidentBuffer(length: hidden * 4, label: "qwen4.moeOutput")))
        expertTable = try Qwen4ExpertTable(context: context, routed: routed, label: "qwen4.expertTable")
        experts = try Qwen4ExpertCache(
            context: context, archive: archive, capacity: options.expertCacheSlots,
            expertsPerLayer: configuration.numExperts,
            layout: Qwen4ExpertLayout(
                hidden: hidden, intermediate: configuration.moeIntermediateSize, groupSize: configuration.groupSize))
        deltaNetScratch = try Qwen4DeltaNetScratch(context: context, shape: deltaShape)
        attentionScratch = try Qwen4AttentionScratch(context: context, shape: attentionShape)
        step = try Qwen4StepState(context: context)
        logits = try context.makeResidentBuffer(length: lmHead.rows * 4, label: "qwen4.logits")
        guard let allocator = context.device.makeCommandAllocator(), let event = context.device.makeSharedEvent() else {
            throw Qwen4MetalError.unavailable("a command allocator")
        }
        self.allocator = allocator
        self.event = event
        context.commitResidency()
        reset()
    }

    public func reset() {
        position = 0
        history = hasher.makeHistory()
        pleState.reset()
        for layer in layers {
            switch layer.mixer {
            case .deltaNet(_, let state):
                state.reset()
            case .attention:
                break
            }
        }
    }

    public var contextLength: Int { position }

    public func forward(token: Int) throws -> Int {
        precondition(position < options.maxPositions, "the context is full")
        let started = Date()
        writeEmbedding(token: token)
        let rows = hasher.rows(for: Int64(token), history: history)
        history.advance(with: Int64(token))
        pleWeights.gather(rows: rows, into: pleScratch.embedding.contents().bindMemory(to: Float.self, capacity: configuration.pleEmbedDim))
        step.set(position: position, token: token)

        for index in layers.indices {
            try run { encoder in
                if index > 0 {
                    encodeExperts(encoder: encoder, layer: index - 1)
                    Qwen4HyperConnectionKernels.dispatchBarrier(encoder)
                }
                encodeLayerUntilRouter(encoder: encoder, index: index)
            }
            if let onLayer {
                let count = configuration.hyperHiddenSize
                onLayer(index, UnsafeBufferPointer(start: hyperBuffers.hyper.buffer.contents().bindMemory(to: Float.self, capacity: count), count: count))
            }
            let selection = readIndices(routerBuffers)
            let ioStarted = Date()
            let acquired = try experts.acquire(layer: index, experts: selection)
            statistics.expertSeconds += Date().timeIntervalSince(ioStarted)
            for (slot, addresses) in acquired.enumerated() {
                expertTable.setRouted(slot, addresses)
            }
            expertTable.setShared(layers[index].sharedExpert, gate: layers[index].sharedGate)
        }
        try run { encoder in
            encodeExperts(encoder: encoder, layer: layers.count - 1)
            Qwen4HyperConnectionKernels.dispatchBarrier(encoder)
            mixerHyper.encodeInjectNorm(
                encoder: encoder, buffers: hyperBuffers, blockOutput: moeBuffers.output, inject: hyperBuffers.inject,
                norm: finalHyper.norm)
            Qwen4HyperConnectionKernels.dispatchBarrier(encoder)
            mixerHyper.encodeMix(encoder: encoder, weights: finalHyper, buffers: hyperBuffers, writesInject: false)
            Qwen4HyperConnectionKernels.dispatchBarrier(encoder)
            lmHeadKernel.encode(encoder: encoder, matrix: lmHead, input: hyperBuffers.mixed, output: Qwen4BufferSlice(logits))
        }
        if let onLogits {
            onLogits(UnsafeBufferPointer(start: logits.contents().bindMemory(to: Float.self, capacity: lmHead.rows), count: lmHead.rows))
        }
        position += 1
        statistics.tokens += 1
        statistics.seconds += Date().timeIntervalSince(started)
        statistics.expertHits = experts.statistics.hits
        statistics.expertMisses = experts.statistics.misses
        return argmax()
    }

    func encodeLayerUntilRouter(encoder: any MTL4ComputeCommandEncoder, index: Int) {
        let layer = layers[index]
        let pending = index > 0 ? moeBuffers.output : nil
        let pendingInject = index > 0 ? hyperBuffers.inject : nil
        if index == pleLayer {
            ple.encode(
                encoder: encoder, weights: pleWeights, state: pleState, scratch: pleScratch, hyperBuffers: hyperBuffers,
                blockOutput: pending, inject: pendingInject)
            Qwen4HyperConnectionKernels.dispatchBarrier(encoder)
            hyper.encodeInjectNorm(
                encoder: encoder, buffers: hyperBuffers, blockOutput: nil, inject: nil, norm: layer.attentionHyper.norm)
        } else {
            hyper.encodeInjectNorm(
                encoder: encoder, buffers: hyperBuffers, blockOutput: pending, inject: pendingInject,
                norm: layer.attentionHyper.norm)
        }
        Qwen4HyperConnectionKernels.dispatchBarrier(encoder)
        hyper.encodeMix(encoder: encoder, weights: layer.attentionHyper, buffers: hyperBuffers, writesInject: true)
        Qwen4HyperConnectionKernels.dispatchBarrier(encoder)
        switch layer.mixer {
        case .deltaNet(let weights, let state):
            deltaNet.encode(
                encoder: encoder, weights: weights, state: state, scratch: deltaNetScratch, input: hyperBuffers.mixed,
                output: Qwen4BufferSlice(blockOutput))
        case .attention(let weights, let cache):
            attention.encode(
                encoder: encoder, weights: weights, cache: cache, scratch: attentionScratch, step: step,
                input: hyperBuffers.mixed, output: Qwen4BufferSlice(blockOutput))
        }
        Qwen4HyperConnectionKernels.dispatchBarrier(encoder)
        hyper.encodeInjectNorm(
            encoder: encoder, buffers: hyperBuffers, blockOutput: Qwen4BufferSlice(blockOutput), inject: hyperBuffers.inject,
            norm: layer.mlpHyper.norm)
        Qwen4HyperConnectionKernels.dispatchBarrier(encoder)
        hyper.encodeMix(encoder: encoder, weights: layer.mlpHyper, buffers: hyperBuffers, writesInject: true)
        Qwen4HyperConnectionKernels.dispatchBarrier(encoder)
        router.encode(encoder: encoder, gate: layer.routerGate, buffers: routerBuffers)
    }

    func readIndices(_ buffers: Qwen4RouterBuffers) -> [Int] {
        let count = configuration.numExpertsPerTok
        let values = buffers.indices.buffer.contents().bindMemory(to: UInt32.self, capacity: count)
        return (0..<count).map { Int(values[$0]) }
    }

    func encodeExperts(encoder: any MTL4ComputeCommandEncoder, layer: Int) {
        moe.encode(encoder: encoder, experts: expertTable, buffers: moeBuffers)
    }

    func run(_ encode: (any MTL4ComputeCommandEncoder) -> Void) throws {
        allocator.reset()
        guard let commandBuffer = context.device.makeCommandBuffer() else {
            throw Qwen4MetalError.unavailable("a command buffer")
        }
        commandBuffer.beginCommandBuffer(allocator: allocator)
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw Qwen4MetalError.unavailable("a compute encoder")
        }
        encode(encoder)
        encoder.endEncoding()
        commandBuffer.endCommandBuffer()
        context.queue.commit([commandBuffer])
        let target = event.signaledValue + 1
        context.queue.signalEvent(event, value: target)
        let waitStarted = Date()
        guard event.wait(untilSignaledValue: target, timeoutMS: 30_000) else {
            throw Qwen4MetalError.timedOut("a decode step")
        }
        statistics.gpuWaitSeconds += Date().timeIntervalSince(waitStarted)
    }

    func writeEmbedding(token: Int) {
        let hidden = configuration.hiddenSize
        let groupSize = embeddingGroupSize
        let groups = hidden / groupSize
        let destination = hyperBuffers.hyper.buffer.contents().bindMemory(to: Float.self, capacity: hidden * configuration.hcCount)
        let packed = embedding.weight.baseAddress! + token * hidden / 2
        for group in 0..<groups {
            let scaleBits = embedding.scales.loadUnaligned(fromByteOffset: (token * groups + group) * 2, as: UInt16.self)
            let biasBits = embedding.biases.loadUnaligned(fromByteOffset: (token * groups + group) * 2, as: UInt16.self)
            let scale = Float(bitPattern: UInt32(scaleBits) << 16)
            let bias = Float(bitPattern: UInt32(biasBits) << 16)
            for j in 0..<groupSize {
                let column = group * groupSize + j
                let byte = packed.load(fromByteOffset: column / 2, as: UInt8.self)
                let value = scale * Float(column % 2 == 0 ? byte & 0xF : byte >> 4) + bias
                for stream in 0..<configuration.hcCount {
                    destination[stream * hidden + column] = value
                }
            }
        }
    }

    func argmax() -> Int {
        var maximum: Float = 0
        var index: vDSP_Length = 0
        vDSP_maxvi(logits.contents().bindMemory(to: Float.self, capacity: lmHead.rows), 1, &maximum, &index, vDSP_Length(lmHead.rows))
        return Int(index)
    }
}
