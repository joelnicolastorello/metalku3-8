import Foundation
import QwenFieldfareCore

var arguments = Array(CommandLine.arguments.dropFirst())
var dumpDirectory: URL?
var effort = "off"
if let flag = arguments.firstIndex(of: "--effort"), flag + 1 < arguments.count {
    effort = arguments[flag + 1]
    arguments.removeSubrange(flag...(flag + 1))
}
guard ["off", "low", "high", "xhigh"].contains(effort) else {
    print("--effort must be off, low, high or xhigh")
    exit(2)
}
if let flag = arguments.firstIndex(of: "--dump"), flag + 1 < arguments.count {
    dumpDirectory = URL(fileURLWithPath: arguments[flag + 1])
    arguments.removeSubrange(flag...(flag + 1))
}
let prompt = arguments.first ?? "Hola, ¿quién sos?"
let maxTokens = arguments.dropFirst().first.flatMap(Int.init) ?? 64
let modelDirectory = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("models/Qwen3.8-Flash-Next-4bit")

let loadStarted = Date()
let tokenizer = try await QwenTokenizer.load(from: modelDirectory)
let slots = ProcessInfo.processInfo.environment["QWEN4_EXPERT_SLOTS"].flatMap(Int.init) ?? Qwen4RunnerOptions().expertCacheSlots
let runner = try Qwen4Runner(modelDirectory: modelDirectory, options: Qwen4RunnerOptions(maxPositions: Qwen4AttentionKernels.maxPositions, expertCacheSlots: slots, maxLayers: ProcessInfo.processInfo.environment["QWEN4_LAYERS"].flatMap(Int.init)))
print(String(format: "loaded in %.1f s", Date().timeIntervalSince(loadStarted)))

let text = "<|im_start|>user\n\(prompt)<|im_end|>\n<|im_start|>assistant\n" + (effort == "off" ? "<think>\n\n</think>\n\n" : "<think>\n")
let promptTokens = tokenizer.encode(text).map(Int.init)
print("prompt tokens: \(promptTokens.count)")

if let dumpDirectory {
    try FileManager.default.createDirectory(at: dumpDirectory, withIntermediateDirectories: true)
    let layerFile = dumpDirectory.appendingPathComponent("layers.f32")
    let logitsFile = dumpDirectory.appendingPathComponent("logits.f32")
    FileManager.default.createFile(atPath: layerFile.path, contents: nil)
    FileManager.default.createFile(atPath: logitsFile.path, contents: nil)
    let layerHandle = try FileHandle(forWritingTo: layerFile)
    let logitsHandle = try FileHandle(forWritingTo: logitsFile)
    runner.onLayer = { _, values in layerHandle.write(Data(buffer: values)) }
    runner.onLogits = { values in logitsHandle.write(Data(buffer: values)) }
    try promptTokens.map(Int32.init).withUnsafeBufferPointer {
        try Data(buffer: $0).write(to: dumpDirectory.appendingPathComponent("tokens.i32"))
    }
}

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
while generated.count < maxTokens, !endTokens.contains(next), runner.contextLength < Qwen4AttentionKernels.maxPositions {
    generated.append(Int32(next))
    let decoded = tokenizer.decode(generated)
    print(decoded.dropFirst(printed.count), terminator: "")
    fflush(stdout)
    printed = decoded
    next = try runner.forward(token: next)
}
let decodeSeconds = Date().timeIntervalSince(decodeStarted)
if let dumpDirectory {
    try (promptTokens.map(Int32.init) + generated).withUnsafeBufferPointer {
        try Data(buffer: $0).write(to: dumpDirectory.appendingPathComponent("tokens.i32"))
    }
}
print()
print(String(format: "decode: %d tokens, %.2f tok/s", generated.count, Double(generated.count) / decodeSeconds))
let stats = runner.statistics
print("experts: \(stats.expertHits) hits, \(stats.expertMisses) misses")
print(String(format: "time: total %.2f s, expert reads %.2f s, gpu waits %.2f s, other %.2f s", stats.seconds, stats.expertSeconds, stats.gpuWaitSeconds, stats.seconds - stats.expertSeconds - stats.gpuWaitSeconds))
