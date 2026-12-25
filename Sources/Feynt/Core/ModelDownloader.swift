import CryptoKit
import Foundation
import HuggingFace
import MLXHuggingFace
import MLXLMCommon

/// Lists a catalog repository through Hugging Face and downloads its artifacts in parallel.
@MainActor
final class ModelDownloader: ObservableObject {
    @Published private(set) var isDownloading = false
    @Published private(set) var fraction: Double = 0
    @Published private(set) var detail: String = ""
    @Published private(set) var currentRepo: String?
    @Published private(set) var errorMessage: String?

    private var task: Task<Void, Never>?

    /// Weights, configs and chat templates; everything else in a repo is dead weight here.
    nonisolated private static let wanted = [".safetensors", ".json", ".jinja", ".txt", ".model"]

    func download(_ specs: [ModelSpec], completion: @escaping (Bool) -> Void) {
        guard !isDownloading else { return }
        let missing = specs.filter { !ModelResolver.isPresent($0) }
        guard !missing.isEmpty else {
            completion(true)
            return
        }

        isDownloading = true
        errorMessage = nil
        fraction = 0

        task = Task { [weak self] in
            guard let self else { return }
            var success = true
            for spec in missing {
                if Task.isCancelled { success = false; break }
                self.currentRepo = spec.repo
                self.detail = spec.title
                do {
                    let url = try await Self.fetch(spec: spec) { value, text in
                        Task { @MainActor [weak self] in
                            if value >= 0 { self?.fraction = value }
                            if !text.isEmpty { self?.detail = text }
                        }
                    }
                    ModelResolver.recordLocation(url, for: spec.repo)
                    AppLog.write(
                        "downloaded \(spec.repo) -> \(url.path), "
                            + "\(Paths.formatBytes(Paths.directorySize(url))) on disk")
                } catch is CancellationError {
                    success = false
                    break
                } catch {
                    self.errorMessage = error.localizedDescription
                    AppLog.write("download failed \(spec.repo): \(error.localizedDescription)")
                    success = false
                    break
                }
            }
            self.isDownloading = false
            self.currentRepo = nil
            completion(success)
        }
    }

    func cancel() {
        task?.cancel()
        task = nil
        isDownloading = false
        detail = "cancelled"
    }

    /// The files to fetch, named one by one from the repository's root listing.
    ///
    /// A glob will not do. The client matches with `fnmatch` and no `FNM_PATHNAME`, so `*`
    /// crosses directory separators and `*.safetensors` takes every file in every
    /// subdirectory. Repositories that publish several quantisations of the same weights -
    /// the uncensored 27B ships 2-, 4-, 6- and 8-bit, with the 4-bit one at the root - then
    /// turn a 16 GB download into a 95 GB one, which is what a user sees before anything
    /// else has gone wrong.
    ///
    /// So the root is listed and its files are named exactly. Nothing recursive is ever
    /// asked for, and a repository that rearranges itself fails loudly here rather than
    /// silently pulling five copies of a model.
    /// The commit the listing describes, so the files are fetched from the same version of
    /// the repository that was measured. `main` moves; a model updated between the listing
    /// and the last shard would otherwise be assembled out of two of them.
    nonisolated private static func revision(_ client: HubClient, repo: String) async -> String {
        guard let info = try? await client.getModel(Repo.ID(stringLiteral: repo)),
            let sha = info.sha, !sha.isEmpty
        else { return "main" }
        return sha
    }

    nonisolated private static func rootFiles(
        _ client: HubClient, repo: String, revision: String, only: [String]?
    ) async throws -> (files: [RemoteFile], bytes: Int64) {
        let tree = try await client.modelTree(Repo.ID(stringLiteral: repo), revision: revision)
        let entries = tree.filter { entry in
            entry.type == .file && !entry.path.contains("/")
                && (only?.contains(entry.path) ?? wanted.contains { entry.path.hasSuffix($0) })
        }
        let files = entries.map { RemoteFile(path: $0.path, bytes: Int64($0.size ?? 0)) }
        // A part of a repository is the files named, all of them: one the repository has
        // renamed or dropped is not a download to finish without.
        if let missing = only?.filter({ name in !files.contains { $0.path == name } }),
            !missing.isEmpty
        {
            throw DownloadError.missingFiles(repo, missing)
        }
        return (files, files.reduce(0) { $0 + $1.bytes })
    }

    private static func fetch(
        spec: ModelSpec,
        onProgress: @Sendable @escaping (Double, String) -> Void
    ) async throws -> URL {
        Paths.ensureDirectory(Paths.modelsRoot)
        let client = HubClient(cache: HubCache(cacheDirectory: Paths.modelsRoot))
        let revision: String
        if let pinned = spec.revision { revision = pinned } else { revision = await Self.revision(client, repo: spec.repo) }
        let (files, totalBytes) = try await rootFiles(
            client, repo: spec.repo, revision: revision, only: spec.files)
        guard files.contains(where: { $0.path.hasSuffix(".safetensors") || $0.path.hasSuffix(".weights") }) else {
            throw DownloadError.noWeightsAtRoot(spec.repo)
        }

        // The flat layout the resolver already looks in, rather than the client's
        // content-addressed cache: one directory named after the repository, which is what
        // every other model on disk here looks like.
        let destination = Paths.modelsRoot.appending(
            path: spec.directoryName, directoryHint: .isDirectory)
        let marker = destination.appending(path: ModelResolver.downloadStatusFile)
        try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: true)
        try Data().write(to: marker, options: .atomic)
        // What the listing said, before a byte moves. When a download comes back empty on
        // someone else's machine, this line is the difference between a diagnosis and a
        // guess: it says whether the repository was even described.
        AppLog.write(
            "downloading \(spec.repo)@\(revision.prefix(8)) from "
                + "\(ParallelDownloader.configuredEndpoint.host ?? "?"): \(files.count) files, "
                + "\(Paths.formatBytes(totalBytes)) -> \(destination.path)")
        let started = Date()
        try await ParallelDownloader().download(
            repo: spec.repo, revision: revision, files: files, into: destination
        ) { done in
            // With no total to divide by, the bar cannot move - but the byte count can, and
            // a moving number is the difference between "downloading" and "dead".
            guard totalBytes > 0 else {
                onProgress(-1, "\(Paths.formatBytes(done)) downloaded")
                return
            }
            let fraction = Double(done) / Double(totalBytes)
            let elapsed = max(Date().timeIntervalSince(started), 1)
            let rate = Double(done) / elapsed
            // No rate or estimate until something has actually arrived: dividing the whole
            // model by the first second gives "446 h left", which reads as a broken
            // download rather than as an empty average.
            // A rate computed from the first kilobytes is not a rate: it produced
            // "175 h left" on a download that finished in twenty seconds.
            guard done > 4_000_000 || elapsed > 5 else {
                onProgress(fraction, "starting · \(Paths.formatBytes(totalBytes)) to fetch")
                return
            }
            let remaining = rate > 0 ? Double(totalBytes - done) / rate : 0
            onProgress(
                fraction,
                "\(Paths.formatBytes(done)) of \(Paths.formatBytes(totalBytes)) · "
                    + "\(Paths.formatBytes(Int64(rate)))/s · \(remainingText(remaining)) left")
        }
        for file in files {
            guard let expected = spec.checksums[file.path] else { continue }
            onProgress(1, "checking \(file.path)")
            try await Self.check(destination.appending(path: file.path), sha256: expected, repo: spec.repo)
        }
        try ModelResolver.completeDownload.write(to: marker, options: .atomic)
        return destination
    }

    /// Deletes a file that is not the one that was tested, so that a retry fetches it again.
    nonisolated static func check(_ file: URL, sha256 expected: String, repo: String) async throws {
        let handle = try FileHandle(forReadingFrom: file)
        defer { try? handle.close() }
        var hash = SHA256()
        while let chunk = try autoreleasepool(invoking: { try handle.read(upToCount: 16 << 20) }), !chunk.isEmpty {
            try Task.checkCancellation()
            hash.update(data: chunk)
        }
        guard hash.finalize().map({ String(format: "%02x", $0) }).joined() == expected else {
            try? FileManager.default.removeItem(at: file)
            throw DownloadError.corrupted(repo, file.lastPathComponent)
        }
    }

    nonisolated private static func remainingText(_ seconds: TimeInterval) -> String {
        guard seconds.isFinite, seconds > 0 else { return "—" }
        let minutes = Int(seconds.rounded()) / 60
        if minutes >= 60 { return "\(minutes / 60) h \(minutes % 60) min" }
        if minutes >= 1 { return "\(minutes) min" }
        return "\(Int(seconds.rounded())) s"
    }
}

enum DownloadError: LocalizedError {
    case noWeightsAtRoot(String)
    case missingFiles(String, [String])
    case corrupted(String, String)

    var errorDescription: String? {
        switch self {
        case .noWeightsAtRoot(let repo):
            "\(repo) has no weights at its root — the catalog entry points at the wrong path"
        case .corrupted(let repo, let name):
            "\(repo): \(name) arrived damaged or was replaced; it was deleted, try again"
        case .missingFiles(let repo, let names):
            "\(repo) no longer has \(names.joined(separator: ", ")) at its root — "
                + "the catalog entry names files the repository does not hold"
        }
    }
}
