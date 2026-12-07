import Foundation
import Testing
@testable import QwenFieldfareCore

@Suite struct Qwen4ModelConfigurationTests {
    @Test func decodesPublishedCheckpointConfiguration() throws {
        let configuration = try Qwen4Fixtures.configuration()
        let text = configuration.text
        #expect(text.numHiddenLayers == 48)
        #expect(text.hyperHiddenSize == 10240)
        #expect(text.ngramHeads == 16)
        #expect(text.rotaryDim == 64)
        #expect(text.ropeTheta == 10_000_000)
        #expect(text.eosTokenId == 248_044)
        #expect(text.seed == Qwen4ModelConfiguration.defaultSeed)
        #expect(text.pleLayerIndex(forLayer: 1) == 0)
        #expect(text.pleLayerIndex(forLayer: 2) == nil)
        #expect(text.layerTypes[3] == .fullAttention)
        #expect(text.layerTypes[4] == .linearAttention)
        #expect(configuration.quantization == Qwen4Quantization(groupSize: 32, bits: 4, mode: "affine"))
    }

    @Test func rejectsUnsupportedHyperConnectionCount() throws {
        let data = try Qwen4Fixtures.editedConfiguration { $0["hc_count"] = 2 }
        #expect(throws: Qwen4ConfigurationError.unsupportedValue(field: "hc_count", expected: "4", found: "2")) {
            try Qwen4ModelConfiguration.decode(data)
        }
    }

    @Test func rejectsChangedLayerPattern() throws {
        let data = try Qwen4Fixtures.editedConfiguration { text in
            var types = text["layer_types"] as? [String] ?? []
            types[0] = "full_attention"
            text["layer_types"] = types
        }
        #expect(throws: Qwen4ConfigurationError.self) {
            try Qwen4ModelConfiguration.decode(data)
        }
    }

    @Test func rejectsSiluOutputGate() throws {
        let data = try Qwen4Fixtures.editedConfiguration { $0["output_gate_type"] = "silu" }
        #expect(throws: Qwen4ConfigurationError.unsupportedValue(
            field: "output_gate_type", expected: "sigmoid", found: "silu")) {
            try Qwen4ModelConfiguration.decode(data)
        }
    }

    @Test func readsExplicitSeedWhenPresent() throws {
        let data = try Qwen4Fixtures.editedConfiguration { $0["seed"] = 99 }
        #expect(try Qwen4ModelConfiguration.decode(data).text.seed == 99)
    }

    @Test func reportsMalformedJSON() {
        #expect(throws: Qwen4ConfigurationError.self) {
            try Qwen4ModelConfiguration.decode(Data("{".utf8))
        }
    }
}
