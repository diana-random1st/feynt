import Foundation
import Testing
@testable import Feynt
@testable import FeyntAgent

@MainActor
@Suite struct ParallelDownloaderTests {
    @Test func combinesRangesAndSkipsTheCompletedFileOnResume() async throws {
        let firstChunk = Data(repeating: 0x41, count: 8 << 20)
        let lastChunk = Data([0x42, 0x43])
        let ranges = RecordedValues<String>()
        let progress = RecordedValues<Int64>()
        try await withDownloadServer { request, response in
            let range = request.headers["range"] ?? ""
            ranges.append(range)
            guard request.path == "/fixture/model/resolve/pinned/weights/shard.bin" else {
                response.send(status: 404, contentType: "text/plain", body: Data())
                return
            }
            switch range {
            case "bytes=0-8388607":
                response.send(status: 206, contentType: "application/octet-stream", body: firstChunk)
            case "bytes=8388608-8388609":
                response.send(status: 206, contentType: "application/octet-stream", body: lastChunk)
            default:
                response.send(status: 400, contentType: "text/plain", body: Data())
            }
        } run: { downloader, directory in
            let size = Int64(firstChunk.count + lastChunk.count)
            let files = [RemoteFile(path: "weights/shard.bin", bytes: size)]
            try await downloader.download(
                repo: "fixture/model", revision: "pinned", files: files, into: directory,
                onBytes: { progress.append($0) })

            let destination = directory.appending(path: files[0].path)
            #expect(try Data(contentsOf: destination) == firstChunk + lastChunk)
            #expect(ranges.values == ["bytes=0-8388607", "bytes=8388608-8388609"])
            #expect(progress.values.contains(Int64(firstChunk.count)))
            #expect(progress.values.last == size)
            let partial = destination.appendingPathExtension("part")
            #expect(!FileManager.default.fileExists(atPath: partial.path))

            let resumed = RecordedValues<Int64>()
            try await downloader.download(
                repo: "fixture/model", revision: "pinned", files: files, into: directory,
                onBytes: { resumed.append($0) })
            #expect(resumed.values == [size])
            #expect(ranges.values.count == 2)
        }
    }

    @Test func reportsCumulativeBytesWhenTheListingOmitsAFileSize() async throws {
        let progress = RecordedValues<Int64>()
        try await withDownloadServer { request, response in
            switch (request.path, request.headers["range"]) {
            case ("/fixture/model/resolve/main/config.json", nil):
                response.send(status: 200, contentType: "application/json", body: Data("{}".utf8))
            case ("/fixture/model/resolve/main/weights.bin", "bytes=0-2"):
                response.send(status: 200, contentType: "application/octet-stream", body: Data([1, 2, 3]))
            default:
                response.send(status: 400, contentType: "text/plain", body: Data())
            }
        } run: { downloader, directory in
            let files = [
                RemoteFile(path: "config.json", bytes: 0),
                RemoteFile(path: "weights.bin", bytes: 3),
            ]
            try await downloader.download(
                repo: "fixture/model", files: files, into: directory,
                onBytes: { progress.append($0) })

            #expect(try Data(contentsOf: directory.appending(path: "config.json")) == Data("{}".utf8))
            #expect(try Data(contentsOf: directory.appending(path: "weights.bin")) == Data([1, 2, 3]))
            let totals = progress.values
            #expect(totals.contains(2))
            #expect(totals == totals.sorted())
            #expect(totals.last == 5)
        }
    }

    @Test(arguments: [200, 206])
    func leavesTheDestinationUnpublishedAfterAShortRead(status: Int) async throws {
        try await withDownloadServer { _, response in
            response.send(status: status, contentType: "application/octet-stream", body: Data([1, 2]))
        } run: { downloader, directory in
            let file = RemoteFile(path: "shard.bin", bytes: 3)
            let error = await #expect(throws: ParallelDownloader.Failure.self) {
                try await downloader.download(
                    repo: "fixture/model", files: [file], into: directory, onBytes: { _ in })
            }
            #expect(error?.errorDescription == "shard.bin: expected 3 bytes, got 2")
            #expect(!FileManager.default.fileExists(atPath: directory.appending(path: file.path).path))
        }
    }

    private func withDownloadServer(
        _ handler: @escaping HTTPServer.Handler,
        run: (ParallelDownloader, URL) async throws -> Void
    ) async throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let server = HTTPServer(handler: handler)
        try server.start(port: 0)
        defer {
            server.stop()
            try? FileManager.default.removeItem(at: directory)
        }
        for _ in 0..<100 {
            if let port = server.listeningPort, port != 0 {
                let base = try #require(URL(string: "http://127.0.0.1:\(port)"))
                try await run(ParallelDownloader(base: base, token: "test-fixture"), directory)
                return
            }
            try await Task.sleep(for: .milliseconds(10))
        }
        throw URLError(.cannotConnectToHost)
    }
}

private final class RecordedValues<Value: Sendable>: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [Value] = []

    var values: [Value] { lock.withLock { storage } }

    func append(_ value: Value) {
        lock.withLock { storage.append(value) }
    }
}
