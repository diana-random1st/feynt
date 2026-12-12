import Foundation
import Testing
@testable import Feynt

@Suite struct ModelResolverTests {
    @Test(arguments: ["config.json", "adapter_config.json"])
    func hidesWeightsUntilTheDownloadFinishes(config: String) throws {
        let directory = try fixture()
        defer { try? FileManager.default.removeItem(at: directory) }
        let marker = directory.appending(path: ModelResolver.downloadStatusFile)
        try Data().write(to: marker)
        try Data("{}".utf8).write(to: directory.appending(path: config))
        try Data([1]).write(to: directory.appending(path: "model.safetensors"))
        #expect(!ModelResolver.isInstalled(directory))

        try ModelResolver.completeDownload.write(to: marker)
        #expect(ModelResolver.isInstalled(directory))
    }

    @Test func rejectsAnInterruptedDownloadCreatedBeforeTheMarkerWasIntroduced() throws {
        let directory = try fixture()
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data("{}".utf8).write(to: directory.appending(path: "config.json"))
        try Data([1]).write(to: directory.appending(path: "model-00001-of-00002.safetensors"))
        let partial = directory.appending(path: "model-00002-of-00002.safetensors.part")
        try Data().write(to: partial)
        #expect(!ModelResolver.isInstalled(directory))

        let complete = partial.deletingPathExtension()
        try Data([2]).write(to: complete)
        #expect(ModelResolver.isInstalled(directory))
    }

    private func fixture() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }
}
