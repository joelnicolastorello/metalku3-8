// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "QwenFieldfare",
    platforms: [.macOS(.v26)],
    products: [
        .library(name: "QwenFieldfareCore", targets: ["QwenFieldfareCore"]),
        .executable(name: "QwenFieldfareMac", targets: ["QwenFieldfareMac"]),
        .executable(name: "QwenFieldfareBench", targets: ["QwenFieldfareBench"]),
        .executable(name: "QwenFieldfarePack", targets: ["QwenFieldfarePack"]),
    ],
    dependencies: [
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.3.0"),
    ],
    targets: [
        .target(
            name: "QwenFieldfareCore",
            dependencies: [.product(name: "Tokenizers", package: "swift-transformers")],
            path: "Sources/QwenFieldfareCore",
            sources: [
                "Infrastructure/Metal/MetalContext.swift",
                "Infrastructure/ModelIO/QwenModelDirectory.swift",
                "Infrastructure/ModelIO/QwenResidentCoreLoader.swift",
                "Infrastructure/ModelIO/Sha256Verifier.swift",
                "Kernels/Attention/Attention.swift",
                "Kernels/LinearAttention/QwenDeltaNetKernel.swift",
                "Qwen4/Metal/Qwen4AttentionKernels.swift",
                "Qwen4/Metal/Qwen4DeltaNetKernels.swift",
                "Qwen4/Metal/Qwen4GemvKernel.swift",
                "Qwen4/Metal/Qwen4HyperConnectionKernels.swift",
                "Qwen4/Metal/Qwen4MetalContext.swift",
                "Qwen4/Metal/Qwen4MoeKernels.swift",
                "Qwen4/Metal/Qwen4PLEKernels.swift",
                "Qwen4/Metal/Qwen4RouterKernels.swift",
                "Qwen4/Qwen4CheckpointLayout.swift",
                "Qwen4/Qwen4ExpertCache.swift",
                "Qwen4/Qwen4ModelConfiguration.swift",
                "Qwen4/Qwen4NGramHasher.swift",
                "Qwen4/Qwen4Runner.swift",
                "Qwen4/Qwen4SafetensorsArchive.swift",
                "Qwen4/Qwen4SupportedShape.swift",
                "Runtime/Generation/QwenActiveStreamingMemoryConfiguration.swift",
                "Runtime/Generation/QwenGenerationSupport.swift",
                "Runtime/Generation/QwenQ4ActiveExpertStreamingRunner.swift",
                "Runtime/Generation/QwenQ4ChatRunner.swift",
                "Runtime/Inference/QwenForwardRunner.swift",
                "Runtime/Telemetry/QwenRuntimeTelemetry.swift",
                "Storage/Q4BoundedExpertCache.swift",
                "Storage/Q4ExpertPackedStore.swift",
                "Storage/QwenQ4ExpertStore.swift",
                "Storage/QwenQ4ExpertStoreBuilder.swift",
            ],
            resources: [.copy("Metal")]
        ),
        .target(
            name: "QwenFieldfarePresentation",
            path: "Sources/QwenFieldfareApp/MacPresentation",
            sources: [
                "AboutPanelPresentation.swift",
                "FastMarkdownParser.swift",
                "ModelRevealPolicy.swift",
            ]
        ),
        .executableTarget(
            name: "QwenFieldfareMac",
            dependencies: ["QwenFieldfareCore", "QwenFieldfarePresentation"],
            path: "Sources/QwenFieldfareApp/Mac",
            sources: [
                "App/MacAppIcon.swift",
                "App/RootView.swift",
                "App/QwenFieldfareMacApp.swift",
                "Diagnostics/ChatInspectorView.swift",
                "Generation/ChatMessage.swift",
                "Generation/ChatMessageView.swift",
                "Generation/ChatPromptInputView.swift",
                "Generation/ChatScrollView.swift",
                "Generation/ChatService.swift",
                "Generation/CodeBlockView.swift",
                "Generation/MarkdownContentView.swift",
            ],
            resources: [.copy("Resources/qwenfieldfare-app-icon.png")]
        ),
        .executableTarget(
            name: "QwenFieldfareBench",
            dependencies: ["QwenFieldfareCore"],
            path: "Sources/QwenFieldfareBench"
        ),
        .executableTarget(
            name: "Qwen4Generate",
            dependencies: ["QwenFieldfareCore"],
            path: "Sources/Qwen4Generate"
        ),
        .executableTarget(
            name: "QwenFieldfarePack",
            dependencies: ["QwenFieldfareCore"],
            path: "Sources/QwenFieldfarePack"
        ),
        .testTarget(
            name: "QwenFieldfareCoreTests",
            dependencies: ["QwenFieldfareCore"],
            path: "Tests/QwenFieldfareCore",
            sources: [
                "Kernels/Attention/QwenFP16AttentionBridgeTests.swift",
                "QwenDeltaNetMathTests.swift",
                "QwenActiveStreamingMemoryConfigurationTests.swift",
                "QwenGenerationSupportTests.swift",
                "QwenModelDirectoryTests.swift",
                "QwenRuntimeTelemetryTests.swift",
                "Qwen4/Qwen4AttentionKernelTests.swift",
                "Qwen4/Qwen4CheckpointKernelTests.swift",
                "Qwen4/Qwen4CheckpointLayoutTests.swift",
                "Qwen4/Qwen4DeltaNetKernelTests.swift",
                "Qwen4/Qwen4Fixtures.swift",
                "Qwen4/Qwen4GPUHarness.swift",
                "Qwen4/Qwen4HyperConnectionKernelTests.swift",
                "Qwen4/Qwen4ModelConfigurationTests.swift",
                "Qwen4/Qwen4MoeKernelTests.swift",
                "Qwen4/Qwen4NGramHasherTests.swift",
                "Qwen4/Qwen4RouterKernelTests.swift",
                "Storage/Q4BoundedExpertCacheTests.swift",
                "Storage/QwenQ4ExpertStoreTests.swift",
            ],
            resources: [.copy("Fixtures")]
        ),
        .testTarget(
            name: "QwenFieldfarePresentationTests",
            dependencies: ["QwenFieldfarePresentation"],
            path: "Tests/QwenFieldfarePresentation",
            sources: [
                "AboutPanelPresentationTests.swift",
                "FastMarkdownParserTests.swift",
                "ModelRevealPolicyTests.swift",
            ]
        ),
    ]
)
