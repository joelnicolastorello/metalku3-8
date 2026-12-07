import Foundation

public enum Qwen4CheckpointLayout {
    static let quantizedParts = ["weight", "scales", "biases"]

    public static func requiredTensorNames(configuration: Qwen4TextConfiguration) -> [String] {
        var names = quantized("model.embed_tokens") + quantized("lm_head")
        names += hyperConnection("model.hyper_connection_mixer")
        for layer in 0..<configuration.numHiddenLayers {
            names += layerTensorNames(layer: layer, configuration: configuration)
        }
        return names
    }

    public static func missingTensorNames(weightMap: [String: String], configuration: Qwen4TextConfiguration) -> [String] {
        requiredTensorNames(configuration: configuration).filter { weightMap[$0] == nil }
    }

    static func layerTensorNames(layer: Int, configuration: Qwen4TextConfiguration) -> [String] {
        let prefix = "model.layers.\(layer)"
        var names = hyperConnection(prefix + ".attn_hyper_connection", injects: true)
        names += hyperConnection(prefix + ".mlp_hyper_connection", injects: true)
        names += moe(prefix + ".mlp")
        switch configuration.layerTypes[layer] {
        case .linearAttention:
            names += linearAttention(prefix + ".linear_attn")
        case .fullAttention:
            names += fullAttention(prefix + ".self_attn")
        }
        if configuration.pleLayerIndex(forLayer: layer) != nil {
            names += ple(prefix + ".ple", heads: configuration.ngramHeads, shards: configuration.splitNgramParts)
        }
        return names
    }

    static func quantized(_ prefix: String) -> [String] {
        quantizedParts.map { "\(prefix).\($0)" }
    }

    static func hyperConnection(_ prefix: String, injects: Bool = false) -> [String] {
        [prefix + ".hc_norm.weight"]
            + quantized(prefix + ".input_mix_weight_down")
            + quantized(prefix + ".input_mix_weight_up")
            + (injects ? quantized(prefix + ".block_inject_weight") : [])
    }

    static func moe(_ prefix: String) -> [String] {
        var names = quantized(prefix + ".gate")
        for projection in ["gate_proj", "up_proj", "down_proj"] {
            names += quantized("\(prefix).shared_expert.\(projection)")
            names += quantized("\(prefix).switch_mlp.\(projection)")
        }
        return names + quantized(prefix + ".shared_expert_gate")
    }

    static func linearAttention(_ prefix: String) -> [String] {
        var names = ["A_log", "conv1d.weight", "dt_bias", "norm.weight"].map { "\(prefix).\($0)" }
        for projection in ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"] {
            names += quantized("\(prefix).\(projection)")
        }
        return names
    }

    static func fullAttention(_ prefix: String) -> [String] {
        var names = ["q_norm.weight", "k_norm.weight", "indexer.q_layernorm.weight", "indexer.k_layernorm.weight"]
            .map { "\(prefix).\($0)" }
        for projection in ["q_proj", "k_proj", "v_proj", "o_proj", "indexer.index_qk_proj"] {
            names += quantized("\(prefix).\(projection)")
        }
        return names
    }

    static func ple(_ prefix: String, heads: Int, shards: Int) -> [String] {
        var names = ["conv1d.weight", "norm_conv.weight", "norm_key.weight", "norm_query.weight"]
            .map { "\(prefix).\($0)" }
        if shards > 0 {
            names += ["layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"]
                .map { "\(prefix).ple_embedding.\($0)" }
        }
        names += quantized(prefix + ".key_proj") + quantized(prefix + ".value_proj")
        let tables = shards > 0 ? (0..<shards).map { "shards.\($0)" } : (0..<heads).map { "\($0)" }
        for table in tables {
            names += quantized("\(prefix).ple_embedding.ngram_embedding.\(table)")
        }
        return names
    }
}
