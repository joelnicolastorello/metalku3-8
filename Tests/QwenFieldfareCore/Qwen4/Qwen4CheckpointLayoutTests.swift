import Foundation
import Testing
@testable import QwenFieldfareCore

@Suite struct Qwen4CheckpointLayoutTests {
    @Test func requiredNamesMatchPublishedIndexExactly() throws {
        let configuration = try Qwen4Fixtures.configuration().text
        let weightMap = try Qwen4Fixtures.weightMap()
        let required = Qwen4CheckpointLayout.requiredTensorNames(configuration: configuration)
        #expect(Set(required).count == required.count)
        #expect(Set(required) == Set(weightMap.keys))
    }

    @Test func reportsMissingTensor() throws {
        let configuration = try Qwen4Fixtures.configuration().text
        var weightMap = try Qwen4Fixtures.weightMap()
        weightMap.removeValue(forKey: "model.layers.1.ple.key_proj.scales")
        #expect(Qwen4CheckpointLayout.missingTensorNames(weightMap: weightMap, configuration: configuration)
            == ["model.layers.1.ple.key_proj.scales"])
    }

    @Test func onlyThePleLayerCarriesNGramTables() throws {
        let configuration = try Qwen4Fixtures.configuration().text
        let tables = Qwen4CheckpointLayout.requiredTensorNames(configuration: configuration)
            .filter { $0.contains("ngram_embedding") }
        #expect(tables.count == 384)
        #expect(tables.allSatisfy { $0.hasPrefix("model.layers.1.ple.") })
    }
}
