import Foundation

public enum Qwen4ConfigurationError: Error, LocalizedError, Equatable {
    case unreadable(String)
    case unsupportedValue(field: String, expected: String, found: String)

    public var errorDescription: String? {
        switch self {
        case .unreadable(let detail):
            return "The model configuration cannot be read: \(detail)"
        case .unsupportedValue(let field, let expected, let found):
            return "The configuration field \(field) is \(found); this runtime supports \(expected)."
        }
    }
}

public enum Qwen4LayerType: String, Decodable, Sendable {
    case linearAttention = "linear_attention"
    case fullAttention = "full_attention"
}

public struct Qwen4Quantization: Decodable, Equatable, Sendable {
    public let groupSize: Int
    public let bits: Int
    public let mode: String
}

public struct Qwen4TextConfiguration: Equatable, Sendable {
    public let modelType: String
    public let vocabSize: Int
    public let hiddenSize: Int
    public let layerTypes: [Qwen4LayerType]
    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public let headDim: Int
    public let partialRotaryFactor: Double
    public let ropeTheta: Double
    public let rmsNormEps: Double
    public let numExperts: Int
    public let numExpertsPerTok: Int
    public let moeIntermediateSize: Int
    public let sharedExpertIntermediateSize: Int
    public let linearNumKeyHeads: Int
    public let linearNumValueHeads: Int
    public let linearKeyHeadDim: Int
    public let linearValueHeadDim: Int
    public let linearConvKernelDim: Int
    public let outputGateType: String
    public let hcCount: Int
    public let hcLowrank: Int
    public let indexerNHeads: Int
    public let indexerKvHeads: Int
    public let indexerHeadDim: Int
    public let indexerBudget: Int
    public let indexerCompressRatio: Int
    public let ngramSize: Int
    public let headsPerNgram: Int
    public let ngramVocabSizeBase: Int
    public let pleEmbedDim: Int
    public let pleConvKernelSize: Int
    public let pleLayerIds: [Int]
    public let eosTokenId: Int
    public let seed: Int
    public let groupSize: Int
    public let makeNgramVocabSizeDivisibleBy: Int
    public let splitNgramParts: Int

    public var numHiddenLayers: Int { layerTypes.count }
    public var hyperHiddenSize: Int { hiddenSize * hcCount }
    public var ngramHeads: Int { (ngramSize - 1) * headsPerNgram }
    public var rotaryDim: Int { Int(Double(headDim) * partialRotaryFactor) }

    public func pleLayerIndex(forLayer layer: Int) -> Int? {
        pleLayerIds.firstIndex(of: layer + 1)
    }
}

public struct Qwen4ModelConfiguration: Equatable, Sendable {
    public static let defaultSeed = 1234

    public let text: Qwen4TextConfiguration
    public let quantization: Qwen4Quantization

    public static func load(modelDirectory: String) throws -> Qwen4ModelConfiguration {
        let path = (modelDirectory as NSString).appendingPathComponent("config.json")
        guard let data = FileManager.default.contents(atPath: path) else {
            throw Qwen4ConfigurationError.unreadable("config.json is missing")
        }
        return try decode(data)
    }

    public static func decode(_ data: Data) throws -> Qwen4ModelConfiguration {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let raw: RawModel
        do {
            raw = try decoder.decode(RawModel.self, from: data)
        } catch {
            throw Qwen4ConfigurationError.unreadable(String(describing: error))
        }
        let configuration = Qwen4ModelConfiguration(text: raw.textConfig.resolved(groupSize: raw.quantization.groupSize), quantization: raw.quantization)
        try Qwen4SupportedShape.validate(configuration)
        return configuration
    }
}

private struct RawModel: Decodable {
    let quantization: Qwen4Quantization
    let textConfig: RawText
}

private enum RawTokenID: Decodable {
    case single(Int)
    case list([Int])

    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let value = try? container.decode(Int.self) {
            self = .single(value)
        } else {
            self = .list(try container.decode([Int].self))
        }
    }

    var first: Int {
        switch self {
        case .single(let value): return value
        case .list(let values): return values.first ?? -1
        }
    }
}

private struct RawRopeParameters: Decodable {
    let ropeTheta: Double
}

private struct RawText: Decodable {
    let modelType: String
    let vocabSize: Int
    let hiddenSize: Int
    let layerTypes: [Qwen4LayerType]
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let headDim: Int
    let partialRotaryFactor: Double
    let ropeParameters: RawRopeParameters
    let rmsNormEps: Double
    let numExperts: Int
    let numExpertsPerTok: Int
    let moeIntermediateSize: Int
    let sharedExpertIntermediateSize: Int
    let linearNumKeyHeads: Int
    let linearNumValueHeads: Int
    let linearKeyHeadDim: Int
    let linearValueHeadDim: Int
    let linearConvKernelDim: Int
    let outputGateType: String
    let hcCount: Int
    let hcLowrank: Int
    let indexerNHeads: Int
    let indexerKvHeads: Int
    let indexerHeadDim: Int
    let indexerBudget: Int
    let indexerCompressRatio: Int
    let ngramSize: Int
    let headsPerNgram: Int
    let ngramVocabSizeBase: Int
    let pleEmbedDim: Int
    let pleConvKernelSize: Int
    let pleLayerIds: [Int]
    let eosTokenId: RawTokenID
    let seed: Int?
    let makeNgramVocabSizeDivisibleBy: Int?
    let splitNgramParts: Int?

    func resolved(groupSize: Int) -> Qwen4TextConfiguration {
        Qwen4TextConfiguration(
            modelType: modelType, vocabSize: vocabSize, hiddenSize: hiddenSize, layerTypes: layerTypes,
            numAttentionHeads: numAttentionHeads, numKeyValueHeads: numKeyValueHeads, headDim: headDim,
            partialRotaryFactor: partialRotaryFactor, ropeTheta: ropeParameters.ropeTheta,
            rmsNormEps: rmsNormEps, numExperts: numExperts, numExpertsPerTok: numExpertsPerTok,
            moeIntermediateSize: moeIntermediateSize, sharedExpertIntermediateSize: sharedExpertIntermediateSize,
            linearNumKeyHeads: linearNumKeyHeads, linearNumValueHeads: linearNumValueHeads,
            linearKeyHeadDim: linearKeyHeadDim, linearValueHeadDim: linearValueHeadDim,
            linearConvKernelDim: linearConvKernelDim, outputGateType: outputGateType,
            hcCount: hcCount, hcLowrank: hcLowrank, indexerNHeads: indexerNHeads,
            indexerKvHeads: indexerKvHeads, indexerHeadDim: indexerHeadDim, indexerBudget: indexerBudget,
            indexerCompressRatio: indexerCompressRatio, ngramSize: ngramSize, headsPerNgram: headsPerNgram,
            ngramVocabSizeBase: ngramVocabSizeBase, pleEmbedDim: pleEmbedDim,
            pleConvKernelSize: pleConvKernelSize, pleLayerIds: pleLayerIds,
            eosTokenId: eosTokenId.first, seed: seed ?? Qwen4ModelConfiguration.defaultSeed, groupSize: groupSize,
            makeNgramVocabSizeDivisibleBy: makeNgramVocabSizeDivisibleBy ?? 1, splitNgramParts: splitNgramParts ?? 0)
    }
}
