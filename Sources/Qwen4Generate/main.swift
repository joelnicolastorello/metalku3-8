import Foundation
import QwenFieldfareCore

let arguments = CommandLine.arguments.dropFirst()
let prompt = arguments.first ?? "Hola, ¿quién sos?"
let maxTokens = arguments.dropFirst().first.flatMap(Int.init) ?? 64
let modelDirectory = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("models/Qwen4-35B-A3B-4bit-text")

let loadStarted = Date()
let tokenizer = try await QwenTokenizer.load(from: modelDirectory)
let runner = try Qwen4Runner(modelDirectory: modelDirectory, options: Qwen4RunnerOptions(maxPositions: 4096))
print(String(format: "loaded in %.1f s", Date().timeIntervalSince(loadStarted)))

let text = "<|im_start|>user\n\(prompt)<|im_end|>\n<|im_start|>assistant\n<think></think>"
let promptTokens = tokenizer.encode(text).map(Int.init)
print("prompt tokens: \(promptTokens.count)")

let prefillStarted = Date()
var next = 0
for token in promptTokens {
    next = try runner.forward(token: token)
}
let prefillSeconds = Date().timeIntervalSince(prefillStarted)
print(String(format: "prefill: %.2f tok/s", Double(promptTokens.count) / prefillSeconds))

let endTokens = Set([runner.configuration.eosTokenId] + tokenizer.encode("<|im_end|>").map(Int.init))
var generated: [Int32] = []
var printed = ""
let decodeStarted = Date()
while generated.count < maxTokens, !endTokens.contains(next), runner.contextLength < 4096 {
    generated.append(Int32(next))
    let decoded = tokenizer.decode(generated)
    print(decoded.dropFirst(printed.count), terminator: "")
    fflush(stdout)
    printed = decoded
    next = try runner.forward(token: next)
}
let decodeSeconds = Date().timeIntervalSince(decodeStarted)
print()
print(String(format: "decode: %d tokens, %.2f tok/s", generated.count, Double(generated.count) / decodeSeconds))
print("experts: \(runner.statistics.expertHits) hits, \(runner.statistics.expertMisses) misses")
