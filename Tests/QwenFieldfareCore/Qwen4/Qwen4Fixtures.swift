import Foundation
import Testing
@testable import QwenFieldfareCore

enum Qwen4Fixtures {
    static func data(named name: String) throws -> Data {
        let url = try #require(Bundle.module.url(forResource: name, withExtension: "json", subdirectory: "Fixtures/Qwen4"))
        return try Data(contentsOf: url)
    }

    static func configuration() throws -> Qwen4ModelConfiguration {
        try Qwen4ModelConfiguration.decode(try data(named: "config"))
    }

    static func weightMap() throws -> [String: String] {
        let root = try JSONSerialization.jsonObject(with: try data(named: "model.safetensors.index")) as? [String: Any]
        return try #require(root?["weight_map"] as? [String: String])
    }

    static func editedConfiguration(_ edit: (inout [String: Any]) -> Void) throws -> Data {
        let object = try JSONSerialization.jsonObject(with: try data(named: "config"))
        var root = try #require(object as? [String: Any])
        var text = try #require(root["text_config"] as? [String: Any])
        edit(&text)
        root["text_config"] = text
        return try JSONSerialization.data(withJSONObject: root)
    }
}
