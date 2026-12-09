// swift-tools-version: 6.2
// A minimal OpenAI-compatible front end over mlx-swift-lm (the Swift language-model library of
// the MLX project), for the benchmarks of tools/bench. Built with xcodebuild (see README), which
// compiles MLX's Metal shaders; `swift build` does not.
import PackageDescription

let package = Package(
    name: "swift-server",
    platforms: [.macOS(.v14)],
    dependencies: [
        // exact versions, the latest released on 2026-12-09 (docs/bench.md, Setup). mlx-swift is
        // named here only to pin it: mlx-swift-lm 3.33.0 takes any 0.33.x.
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", exact: "3.33.0"),
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.1"),
        .package(url: "https://github.com/huggingface/swift-huggingface", exact: "1.0.2"),
        .package(url: "https://github.com/huggingface/swift-transformers", exact: "1.4.0"),
    ],
    targets: [
        .executableTarget(
            name: "swift-server",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "HuggingFace", package: "swift-huggingface"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ],
            // top-level code sharing the model between connection threads, written for Swift 5's
            // checking
            swiftSettings: [.swiftLanguageMode(.v5)]
        )
    ]
)
