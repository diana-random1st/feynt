// swift-tools-version:5.9
import Foundation
import PackageDescription

let package = Package(
    name: "Feynt",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "FeyntInference", targets: ["FeyntInference"]),
        // Computer use, shared with Diana: the action language, agent loop and risk gate.
        .library(name: "FeyntComputerCore", targets: ["FeyntComputerCore"]),
        // Its macOS side and ComputerHost, the entry point an app hosts.
        .library(name: "FeyntComputer", targets: ["FeyntComputer"]),
    ],
    dependencies: [
        // Apple's package plus two patches this drafter needs: hidden states from a
        // chosen ladder of target layers, and capture/rollback of a speculative round's
        // gated-delta recurrence. Both are proposed upstream; when they land this becomes
        // an ordinary versioned dependency on ml-explore/mlx-swift-lm. The dflash-qwen4
        // branch adds the Qwen4 MoE (upstream PR 870) on top of them.
        .package(url: "https://github.com/random1st/mlx-swift-lm", branch: "dflash-qwen4"),
        // The DFlash 2 drafter that replaced the MTP path; built against the same branch of
        // mlx-swift-lm, which is why it moves with it.
        .package(url: "https://github.com/random1st/dflash-swift", branch: "dflash-qwen4"),
        .package(url: "https://github.com/huggingface/swift-huggingface", from: "0.9.0"),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.3.0"),
    ],
    targets: [
        .executableTarget(
            name: "Feynt",
            dependencies: [
                "FeyntStream",
                "FeyntInference",
                "FeyntNeutrino",
                "FeyntAgent",
                "FeyntComputer",
                "FeyntComputerCore",
                .product(name: "DFlashKit", package: "dflash-swift"),
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXVLM", package: "mlx-swift-lm"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "HuggingFace", package: "swift-huggingface"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ],
            path: "Sources/Feynt"),
        .target(
            name: "FeyntInference",
            dependencies: [
                "FeyntStream",
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]),
        // The low-memory runtime: Qwen3.5-MoE in Metal, routed experts streamed from SSD.
        // No MLX here on purpose - see Sources/FeyntStream/README.md.
        .target(name: "FeyntStream", path: "Sources/FeyntStream", exclude: ["Vendor/TurboFieldfare/LICENSE"]),
        // Neutrino-2: prompt, sampling, drafting and cache around Fermion's Metal library, which
        // is opened at run time. No MLX: it cannot read these weights.
        .target(name: "FeyntNeutrino", exclude: ["NOTICE"]),
        // The terminal agent: its tools, sandbox and loop, and the folder boundary the app's
        // read-only tools share. Foundation only, so the `feynt` command links no MLX.
        .target(name: "FeyntAgent"),
        // Installed as `feynt`. Named apart from the app because `Feynt` and `feynt` are one
        // file on a case-insensitive volume.
        .executableTarget(name: "feynt-cli", dependencies: ["FeyntAgent", "CEdit"]),
        // Computer use core, derived from Freefall (MIT, see Sources/FeyntComputerCore/NOTICE).
        // Pure logic: action language, model sessions, agent loop, risk gate. No AppKit.
        .target(name: "FeyntComputerCore", exclude: ["NOTICE"]),
        // Its macOS side: reading the screen through Accessibility and screenshots, acting
        // with synthetic input, the overlay and the confirmation panel.
        .target(name: "FeyntComputer", dependencies: ["FeyntComputerCore"]),
        // The system's libedit, for line editing and history at the `feynt` prompt.
        .systemLibrary(name: "CEdit", path: "Sources/CEdit"),
    ]
)

// The logic that decides what a model may touch - folder, secrets, addresses, the tool
// budget - checked without a model, in seconds: `FEYNT_TESTS=1 swift test`. Protocol and
// generation tests run against a live app instead; see `Tests/e2e`.
//
// Behind a variable because a test target that imports the executable changes how Xcode
// builds it: with this target present `package-app.sh` produced a 34.7 MB binary against
// 22.5 MB without it, the same source. A release must not be a different build because
// tests exist.
if ProcessInfo.processInfo.environment["FEYNT_TESTS"] == "1" {
    package.targets.append(
        .testTarget(
            name: "FeyntTests", dependencies: ["Feynt", "FeyntStream", "FeyntAgent"], path: "Tests/FeyntTests",
            // Schema fixtures of the structured-output tests vendored from mac-mlx.
            resources: [.copy("MacMLXConstraint/Fixtures")]))
    package.targets.append(
        .testTarget(name: "FeyntNeutrinoTests", dependencies: ["FeyntNeutrino"]))
    package.targets.append(
        .testTarget(name: "FeyntComputerCoreTests", dependencies: ["FeyntComputerCore"], exclude: ["Fixtures"]))
}
