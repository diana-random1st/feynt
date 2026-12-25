import Foundation
import Testing
@testable import Feynt

@Suite struct ModelPresetTests {
    private func gigabytes(_ count: Int64) -> Int64 { count << 30 }

    @Test(arguments: [
        (8, "qwen3.5-2b"), (16, "neutrino"), (18, "neutrino"), (24, "neutrino"), (32, "moe"), (36, "moe"),
        (48, "moe"), (64, "qwen4"), (128, "qwen4"),
    ] as [(Int64, String)])
    func recommendsTheStrongestModelThatFits(memory: Int64, name: String) {
        let expected = [
            "qwen3.5-2b": ModelCatalog.tiny, "neutrino": ModelCatalog.neutrino,
            "moe": ModelCatalog.uncensoredMoE, "qwen4": ModelCatalog.qwen4Uncensored,
        ][name]
        #expect(ModelCatalog.recommended(memory: gigabytes(memory), neutrinoRuns: true) == expected)
    }

    @Test func theFourBReplacesNeutrinoWhereItCannotRun() {
        for memory in [16, 18, 24] as [Int64] {
            #expect(ModelCatalog.recommended(memory: gigabytes(memory), neutrinoRuns: false) == ModelCatalog.small)
        }
        #expect(ModelCatalog.recommended(memory: gigabytes(64), neutrinoRuns: false) == ModelCatalog.qwen4Uncensored)
    }

    @Test func warnsAboutAModelThatDoesNotFit() {
        #expect(ModelCatalog.fit(ModelCatalog.qwen4Uncensored, memory: gigabytes(16)) == .tooLarge)
        #expect(ModelCatalog.fit(ModelCatalog.qwen4Uncensored, memory: gigabytes(48)) == .tight)
    }

    @MainActor @Test func aSavedChoiceIsNeverReplaced() throws {
        let name = "feynt-tests-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: name))
        defer { defaults.removePersistentDomain(forName: name) }
        #expect(AppSettings(defaults: defaults, memory: gigabytes(16)).selectedModelID
            == ModelCatalog.recommended(memory: gigabytes(16)).id)
        defaults.set(true, forKey: "wizardCompleted")
        #expect(AppSettings(defaults: defaults, memory: gigabytes(16)).selectedModelID == ModelCatalog.defaultModel.id)
        defaults.set(ModelCatalog.pi.id, forKey: "selectedModelID")
        #expect(AppSettings(defaults: defaults, memory: gigabytes(16)).selectedModelID == ModelCatalog.pi.id)
    }
}

@Suite struct NeutrinoIntegrationTests {
    @Test func everyDownloadedWeightIsPinned() {
        let spec = ModelCatalog.neutrino
        #expect(spec.revision?.count == 40 && spec.drafterRevision?.count == 40)
        #expect(spec.license?.attribution == "Powered by Neutrino, Fermion Research")
        for name in ["neutrino-2-mac.weights", "neutrino-2-draft-mac-v4.weights", "tokenizer.json"] {
            #expect(spec.checksums[name]?.count == 64)
        }
    }

    @Test func aDamagedFileIsDeleted() async throws {
        let file = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: file) }
        try Data("abc".utf8).write(to: file)
        let sum = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        try await ModelDownloader.check(file, sha256: sum, repo: "r")
        #expect(FileManager.default.fileExists(atPath: file.path))
        await #expect(throws: (any Error).self) {
            try await ModelDownloader.check(file, sha256: String(repeating: "0", count: 64), repo: "r")
        }
        #expect(!FileManager.default.fileExists(atPath: file.path))
    }

    @Test func packedWeightsCountAsInstalled() throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data("{}".utf8).write(to: directory.appending(path: "config.json"))
        let partial = directory.appending(path: "neutrino-2-mac.weights.part")
        try Data([1]).write(to: partial)
        #expect(!ModelResolver.isInstalled(directory))
        try FileManager.default.moveItem(at: partial, to: partial.deletingPathExtension())
        #expect(ModelResolver.isInstalled(directory))
    }

    @Test func thinkingAndToolsReachTheRuntime() {
        var options = GenerationOptions(maxTokens: 100)
        options.thinking = false
        #expect(NeutrinoEngine.request(options).effort == .none)
        options.thinking = true
        #expect(NeutrinoEngine.request(options).effort == .medium)
        options.reasoningEffort = "xhigh"
        #expect(NeutrinoEngine.request(options).effort == .xhigh)
        #expect(NeutrinoEngine.request(options).maxTokens == 100)
    }
}
