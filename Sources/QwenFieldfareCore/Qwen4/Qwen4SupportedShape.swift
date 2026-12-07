import Foundation

enum Qwen4SupportedShape {
    static let fullAttentionInterval = 4
    static let layerPattern = "three linear layers then one full layer"

    struct Check {
        let field: String
        let expected: String
        let found: String

        init(_ field: String, _ expected: Int, _ found: Int) {
            self.field = field
            self.expected = String(expected)
            self.found = String(found)
        }

        init(_ field: String, _ expected: String, _ found: String) {
            self.field = field
            self.expected = expected
            self.found = found
        }
    }

    struct Profile {
        let name: String
        let modelType: String
        let hidden: Int
        let layers: Int
        let heads: Int
        let linearValueHeads: Int
        let experts: Int
        let expertsPerToken: Int
        let moeIntermediate: Int
        let hcLowrank: Int
        let pleEmbedDim: Int
        let groupSize: Int
    }

    static let profiles = [
        Profile(
            name: "Qwen4-35B-A3B", modelType: "qwen4_moe_text", hidden: 2048, layers: 40, heads: 16,
            linearValueHeads: 32, experts: 256, expertsPerToken: 8, moeIntermediate: 512, hcLowrank: 256,
            pleEmbedDim: 2048, groupSize: 64),
        Profile(
            name: "Qwen3.8-Flash-Next", modelType: "qwen4_exp_text", hidden: 2560, layers: 48, heads: 24,
            linearValueHeads: 48, experts: 512, expertsPerToken: 10, moeIntermediate: 640, hcLowrank: 320,
            pleEmbedDim: 2560, groupSize: 32),
    ]

    static func validate(_ configuration: Qwen4ModelConfiguration) throws {
        var firstFailure: (field: String, expected: String, found: String)?
        for profile in profiles {
            let failures = checks(for: profile, configuration: configuration).filter { $0.expected != $0.found }
            guard let failure = failures.first else { return }
            if profile.modelType == configuration.text.modelType || firstFailure == nil {
                firstFailure = (failure.field, failure.expected, failure.found)
            }
        }
        let failure = firstFailure!
        throw Qwen4ConfigurationError.unsupportedValue(field: failure.field, expected: failure.expected, found: failure.found)
    }

    private static func checks(for profile: Profile, configuration: Qwen4ModelConfiguration) -> [Check] {
        let text = configuration.text
        return [
            Check("model_type", profile.modelType, text.modelType),
            Check("vocab_size", 248_320, text.vocabSize),
            Check("hidden_size", profile.hidden, text.hiddenSize),
            Check("num_hidden_layers", profile.layers, text.numHiddenLayers),
            Check("layer_types", layerPattern, layerPatternDescription(text.layerTypes)),
            Check("num_attention_heads", profile.heads, text.numAttentionHeads),
            Check("linear_num_value_heads", profile.linearValueHeads, text.linearNumValueHeads),
            Check("num_experts", profile.experts, text.numExperts),
            Check("num_experts_per_tok", profile.expertsPerToken, text.numExpertsPerTok),
            Check("moe_intermediate_size", profile.moeIntermediate, text.moeIntermediateSize),
            Check("shared_expert_intermediate_size", profile.moeIntermediate, text.sharedExpertIntermediateSize),
            Check("hc_lowrank", profile.hcLowrank, text.hcLowrank),
            Check("ple_embed_dim", profile.pleEmbedDim, text.pleEmbedDim),
            Check("quantization.group_size", profile.groupSize, configuration.quantization.groupSize),
        ] + commonChecks(text) + [
            Check("quantization.bits", 4, configuration.quantization.bits),
            Check("quantization.mode", "affine", configuration.quantization.mode),
        ]
    }

    private static func commonChecks(_ text: Qwen4TextConfiguration) -> [Check] {
        [
            Check("num_key_value_heads", 2, text.numKeyValueHeads),
            Check("head_dim", 256, text.headDim),
            Check("rotary_dim", 64, text.rotaryDim),
            Check("linear_num_key_heads", 16, text.linearNumKeyHeads),
            Check("linear_key_head_dim", 128, text.linearKeyHeadDim),
            Check("linear_value_head_dim", 128, text.linearValueHeadDim),
            Check("linear_conv_kernel_dim", 4, text.linearConvKernelDim),
            Check("output_gate_type", "sigmoid", text.outputGateType),
            Check("indexer_n_heads", 4, text.indexerNHeads),
            Check("indexer_kv_heads", 1, text.indexerKvHeads),
            Check("indexer_head_dim", 128, text.indexerHeadDim),
            Check("indexer_budget", 2048, text.indexerBudget),
            Check("indexer_compress_ratio", 4, text.indexerCompressRatio),
            Check("hc_count", 4, text.hcCount),
            Check("ngram_size", 3, text.ngramSize),
            Check("heads_per_ngram", 8, text.headsPerNgram),
            Check("ple_conv_kernel_size", 4, text.pleConvKernelSize),
            Check("ple_layer_ids", "[2]", String(describing: text.pleLayerIds)),
        ]
    }

    private static func layerPatternDescription(_ types: [Qwen4LayerType]) -> String {
        let matches = types.indices.allSatisfy { index in
            let isFull = (index + 1) % fullAttentionInterval == 0
            return types[index] == (isFull ? Qwen4LayerType.fullAttention : Qwen4LayerType.linearAttention)
        }
        return matches ? layerPattern : types.map { $0.rawValue }.joined(separator: ",")
    }
}
