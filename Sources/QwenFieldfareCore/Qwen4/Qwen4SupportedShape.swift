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

    static func validate(_ configuration: Qwen4ModelConfiguration) throws {
        let checks = modelChecks(configuration.text)
            + attentionChecks(configuration.text)
            + expertChecks(configuration.text)
            + hyperChecks(configuration.text)
            + quantizationChecks(configuration.quantization)
        for check in checks where check.expected != check.found {
            throw Qwen4ConfigurationError.unsupportedValue(
                field: check.field, expected: check.expected, found: check.found)
        }
    }

    private static func modelChecks(_ text: Qwen4TextConfiguration) -> [Check] {
        [
            Check("model_type", "qwen4_moe_text", text.modelType),
            Check("vocab_size", 248_320, text.vocabSize),
            Check("hidden_size", 2048, text.hiddenSize),
            Check("num_hidden_layers", 40, text.numHiddenLayers),
            Check("layer_types", layerPattern, layerPatternDescription(text.layerTypes)),
        ]
    }

    private static func attentionChecks(_ text: Qwen4TextConfiguration) -> [Check] {
        [
            Check("num_attention_heads", 16, text.numAttentionHeads),
            Check("num_key_value_heads", 2, text.numKeyValueHeads),
            Check("head_dim", 256, text.headDim),
            Check("rotary_dim", 64, text.rotaryDim),
            Check("linear_num_key_heads", 16, text.linearNumKeyHeads),
            Check("linear_num_value_heads", 32, text.linearNumValueHeads),
            Check("linear_key_head_dim", 128, text.linearKeyHeadDim),
            Check("linear_value_head_dim", 128, text.linearValueHeadDim),
            Check("linear_conv_kernel_dim", 4, text.linearConvKernelDim),
            Check("output_gate_type", "sigmoid", text.outputGateType),
            Check("indexer_n_heads", 4, text.indexerNHeads),
            Check("indexer_kv_heads", 1, text.indexerKvHeads),
            Check("indexer_head_dim", 128, text.indexerHeadDim),
            Check("indexer_budget", 2048, text.indexerBudget),
            Check("indexer_compress_ratio", 4, text.indexerCompressRatio),
        ]
    }

    private static func expertChecks(_ text: Qwen4TextConfiguration) -> [Check] {
        [
            Check("num_experts", 256, text.numExperts),
            Check("num_experts_per_tok", 8, text.numExpertsPerTok),
            Check("moe_intermediate_size", 512, text.moeIntermediateSize),
            Check("shared_expert_intermediate_size", 512, text.sharedExpertIntermediateSize),
        ]
    }

    private static func hyperChecks(_ text: Qwen4TextConfiguration) -> [Check] {
        [
            Check("hc_count", 4, text.hcCount),
            Check("hc_lowrank", 256, text.hcLowrank),
            Check("ngram_size", 3, text.ngramSize),
            Check("heads_per_ngram", 8, text.headsPerNgram),
            Check("ple_embed_dim", 2048, text.pleEmbedDim),
            Check("ple_conv_kernel_size", 4, text.pleConvKernelSize),
            Check("ple_layer_ids", "[2]", String(describing: text.pleLayerIds)),
        ]
    }

    private static func quantizationChecks(_ quantization: Qwen4Quantization) -> [Check] {
        [
            Check("quantization.bits", 4, quantization.bits),
            Check("quantization.group_size", 64, quantization.groupSize),
            Check("quantization.mode", "affine", quantization.mode),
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
