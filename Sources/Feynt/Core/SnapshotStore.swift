import CryptoKit
import Foundation
import MLX
import MLXLMCommon

/// Prompt snapshots on disk, so a conversation outlives a restart and an idle unload.
///
/// A snapshot has two parts that grow differently, and each is a file of its own:
///
/// - `.rows`, what the attention layers keep for every token: 20 KB a token on Qwen4, 560 MB
///   for a 28k-token agent. A snapshot that continues another one on disk writes only the
///   rows past it and names it as the parent, so a turn costs its own tokens;
/// - `.state`, what the linear layers keep: 63 MB at any length, and useless at any other
///   length. Only the snapshots a next turn can start from keep one.
///
/// Files are named by the count and the hash of the tokens they hold, in a folder named by
/// what the weights and the app were: a snapshot of other weights is never looked at. They
/// are written aside and renamed, and one whose size does not match its own header is
/// removed. Any failure to read is a miss: the prompt is prefilled as without the store.
///
/// Conversations can be read back out of a snapshot, so only the user can open the files, and
/// what nothing has used for a week is removed.
///
/// Reading and writing may overlap: the index is under a lock and a file that goes away
/// under a reader is a miss. Writes must come one at a time.
final class SnapshotStore: @unchecked Sendable {
    /// The caches after `tokenCount` tokens, as ``PrefixCache`` keeps them.
    struct Snapshot {
        let tokenCount: Int
        let target: [any KVCache]
        let drafter: [BaseKVCache]
        let context: MLXArray
    }

    /// Where every model's folder is. A cache folder: macOS leaves it out of backups.
    /// By the bundle's id, so a test copy of the app keeps its own.
    static var root: URL {
        let id = Bundle.main.bundleIdentifier ?? "com.random1st.feynt"
        return FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Library/Caches/\(id)/prompts", directoryHint: .isDirectory)
    }

    private struct Rows {
        let count: Int
        let parent: String?
        let hasHead: Bool
        let bytes: Int
    }

    private struct State {
        let count: Int
        let isRoot: Bool
        let bytes: Int
        var used: Date
    }

    private let directory: URL
    private let byteLimit: Int
    /// Shorter prompts are read again faster than it is worth writing them.
    private let minimumTokens: Int
    private let lock = NSLock()
    private var rows = [String: Rows]()
    private var states = [String: State]()
    private var seenErasures = 0

    /// Rows files read for one snapshot at most; the next one is written whole.
    private static let longestChain = 64
    private static let shelfLife: TimeInterval = 7 * 24 * 3600
    private static let format = "1"

    private static let erasureLock = NSLock()
    nonisolated(unsafe) private static var erasures = 0

    /// - Parameter label: what the folder is called, the same for every version of a model:
    ///   folders of the label with another `key` are outdated and removed.
    init(
        root: URL = SnapshotStore.root, label: String, key: String,
        byteLimit: Int = 10_000_000_000, minimumTokens: Int = 512
    ) throws {
        let digest = Self.hex(SHA256.hash(data: Data((Self.format + "\n" + key).utf8)))
        directory = root.appending(path: "\(label)-\(digest)", directoryHint: .isDirectory)
        self.byteLimit = byteLimit
        self.minimumTokens = minimumTokens
        let files = FileManager.default
        try files.createDirectory(
            at: directory, withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700])
        try files.setAttributes([.posixPermissions: 0o700], ofItemAtPath: root.path)
        for other in (try? files.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? []
        where other.lastPathComponent != directory.lastPathComponent {
            let name = other.lastPathComponent
            let outdated = name.dropLast(digest.count) == "\(label)-"
            if outdated || Self.lastUse(of: other).timeIntervalSinceNow < -Self.shelfLife {
                try? files.removeItem(at: other)
            }
        }
        seenErasures = Self.erasureLock.withLock { Self.erasures }
        lock.withLock { scan() }
    }

    /// What the weights in `directories` are, without reading them: a file that was replaced
    /// has another size or date.
    static func key(directories: [URL?]) -> String {
        var lines = [Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "development"]
        for directory in directories.compactMap({ $0?.resolvingSymlinksInPath() }) {
            lines.append(directory.path)
            let files = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
            for file in files.sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
            where ["safetensors", "json"].contains(file.pathExtension) {
                let values = try? FileManager.default.attributesOfItem(atPath: file.resolvingSymlinksInPath().path)
                let date = (values?[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
                lines.append("\(file.lastPathComponent) \(values?[.size] as? Int ?? 0) \(date)")
            }
        }
        return lines.joined(separator: "\n")
    }

    /// Removes every model's snapshots; stores in use start over.
    static func eraseAll(root: URL = SnapshotStore.root) {
        erasureLock.withLock {
            erasures += 1
            let folders = try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
            for folder in folders ?? [] { try? FileManager.default.removeItem(at: folder) }
        }
    }

    // MARK: - Reading

    /// The longest snapshot of the start of `prompt` with more than `count` tokens, read, and
    /// whether it is a system prompt's. At least one token of the prompt is left over.
    func load(prompt: [Int], longerThan count: Int) -> (snapshot: Snapshot, isRoot: Bool)? {
        let found = lock.withLock { () -> (name: String, chain: [String], state: State)? in
            refresh()
            let counts = Set(states.values.map(\.count)).filter { $0 > count && $0 < prompt.count }
            for name in Self.names(prompt, counts: counts.sorted()).reversed() {
                if let state = states[name], let chain = chain(name) { return (name, chain, state) }
            }
            return nil
        }
        guard let found else { return nil }
        let start = Date()
        do {
            let snapshot = try read(found.name, chain: found.chain)
            let now = Date()
            lock.withLock { states[found.name]?.used = now }
            try? FileManager.default.setAttributes(
                [.modificationDate: now], ofItemAtPath: url(found.name, "state").path)
            AppLog.write(String(
                format: "prompt cache: read %d tokens from disk in %.0f ms, %d files",
                snapshot.tokenCount, now.timeIntervalSince(start) * 1000, found.chain.count + 1))
            return (snapshot, found.state.isRoot)
        } catch {
            AppLog.write("prompt cache: dropped an unreadable snapshot: \(error.localizedDescription)")
            lock.withLock {
                try? FileManager.default.removeItem(at: url(found.name, "state"))
                for name in found.chain { try? FileManager.default.removeItem(at: url(name, "rows")) }
                scan()
            }
            return nil
        }
    }

    private func read(_ name: String, chain: [String]) throws -> Snapshot {
        // The sizes were checked when the files were listed; they may have changed since, and
        // mlx fills what a short file lacks with nothing.
        let files = chain.map { url($0, "rows") } + [url(name, "state")]
        for file in files { _ = try Self.header(file) }
        let (arrays, metadata) = try loadArraysAndMetadata(urls: files)
        guard let text = metadata["layout"], let count = metadata["count"].flatMap(Int.init) else {
            throw Failure.malformed
        }
        let layout = try JSONDecoder().decode(Layout.self, from: Data(text.utf8))
        var starts = [0]
        for name in chain.dropLast() { starts.append(Self.count(name)) }

        func caches(_ prefix: String, _ caches: [Layout.Cache]) throws -> [BaseKVCache] {
            try caches.enumerated().map { index, cache in
                let state = try cache.axes.enumerated().map { slot, axis -> MLXArray in
                    let key = "\(prefix).\(index).\(slot)"
                    guard let axis else {
                        guard let array = arrays[key] else { throw Failure.malformed }
                        return array
                    }
                    let parts = starts.compactMap { arrays["\(key)@\($0)"] }
                    let held = prefix == "head" ? count - 1 : count
                    guard parts.count == starts.count, parts.allSatisfy({ $0.ndim > axis }),
                        parts.reduce(0, { $0 + $1.dim(axis) }) == held
                    else { throw Failure.malformed }
                    return parts.count == 1 ? parts[0] : concatenated(parts, axis: axis)
                }
                let type: BaseKVCache.Type
                switch cache.type {
                case "MambaCache": type = MambaCache.self
                case "CacheList": type = CacheList.self
                case "KVCache": type = KVCacheSimple.self
                default: throw Failure.malformed
                }
                guard let restored = try type.restore(state: state, metaState: cache.meta) as? BaseKVCache
                else { throw Failure.malformed }
                return restored
            }
        }
        return Snapshot(
            tokenCount: count, target: try caches("target", layout.target),
            drafter: try caches("head", layout.head), context: arrays["context"] ?? MLXArray(0))
    }

    // MARK: - Writing

    /// A snapshot ready to write: evaluated and apart from the caches it was taken from.
    struct Pending {
        fileprivate let name: String
        fileprivate let count: Int
        fileprivate let isRoot: Bool
        fileprivate let parent: String?
        fileprivate let hasHead: Bool
        fileprivate let layout: Layout
        /// Nil when the rows are on disk already.
        fileprivate let rows: [String: MLXArray]?
        fileprivate let state: [String: MLXArray]
    }

    /// The parts of `snapshots` that are not on disk, shortest first; a snapshot of a model
    /// whose caches the store does not know is left out. Works on the GPU.
    func prepare(_ snapshots: [(tokens: [Int], snapshot: Snapshot, isRoot: Bool)]) -> [Pending] {
        var pending = [Pending]()
        var known = lock.withLock { () -> [String: Rows] in
            refresh()
            return rows
        }
        let saved = lock.withLock { Set(states.keys) }
        for (tokens, snapshot, isRoot) in snapshots.sorted(by: { $0.tokens.count < $1.tokens.count }) {
            let count = tokens.count
            let name = Self.names(tokens, counts: [count])[0]
            guard count >= max(2, minimumTokens), !saved.contains(name) else { continue }
            guard let target = Self.layout(snapshot.target, rows: count),
                let head = Self.layout(snapshot.drafter, rows: count - 1)
            else { continue }
            let hasHead = !head.isEmpty

            var parent: String?
            let isKnown = known[name].map { $0.hasHead == hasHead } == true
            if !isKnown {
                let counts = Set(known.values.map(\.count)).filter { $0 < count }.sorted()
                parent = Self.names(tokens, counts: counts).last { candidate in
                    guard known[candidate]?.hasHead == hasHead,
                        let chain = Self.chain(candidate, in: known)
                    else { return false }
                    return chain.count < Self.longestChain
                }
            }
            let from = parent.map { Self.count($0) } ?? 0

            var newRows = [String: MLXArray]()
            var state = [String: MLXArray]()
            func collect(_ prefix: String, _ caches: [any KVCache], _ layout: [Layout.Cache], from: Int) {
                for (index, cache) in caches.enumerated() {
                    for (slot, array) in cache.state.enumerated() {
                        let key = "\(prefix).\(index).\(slot)"
                        if let axis = layout[index].axes[slot] {
                            newRows["\(key)@\(parent.map { Self.count($0) } ?? 0)"] =
                                array.take(from: from, axis: axis)
                        } else {
                            state[key] = array
                        }
                    }
                }
            }
            collect("target", snapshot.target, target, from: from)
            if hasHead {
                collect("head", snapshot.drafter, head, from: max(0, from - 1))
                state["context"] = snapshot.context
            }
            if isKnown { newRows = [:] }
            newRows = newRows.mapValues { contiguous($0) }
            state = state.mapValues { contiguous($0) }
            eval(Array(newRows.values) + Array(state.values))
            pending.append(
                Pending(
                    name: name, count: count, isRoot: isRoot, parent: parent, hasHead: hasHead,
                    layout: Layout(target: target, head: head), rows: isKnown ? nil : newRows,
                    state: state))
            if !isKnown { known[name] = Rows(count: count, parent: parent, hasHead: hasHead, bytes: 0) }
        }
        return pending
    }

    /// Writes what ``prepare(_:)`` gave, then removes what it replaces and what no longer fits.
    func write(_ pending: [Pending]) {
        guard !pending.isEmpty else { return }
        let start = Date()
        var written = 0
        for item in pending {
            do {
                if let parent = item.parent, lock.withLock({ rows[parent] == nil }) { continue }
                let layout = String(decoding: try JSONEncoder().encode(item.layout), as: UTF8.self)
                if let arrays = item.rows {
                    let bytes = try Self.write(
                        arrays, metadata: ["parent": item.parent ?? "", "head": item.hasHead ? "1" : "0"],
                        to: url(item.name, "rows"))
                    lock.withLock {
                        rows[item.name] = Rows(
                            count: item.count, parent: item.parent, hasHead: item.hasHead, bytes: bytes)
                    }
                    written += bytes
                }
                let bytes = try Self.write(
                    item.state,
                    metadata: ["layout": layout, "count": "\(item.count)", "root": item.isRoot ? "1" : "0"],
                    to: url(item.name, "state"))
                lock.withLock {
                    states[item.name] = State(count: item.count, isRoot: item.isRoot, bytes: bytes, used: Date())
                }
                written += bytes
            } catch {
                AppLog.write("prompt cache: not written: \(error.localizedDescription)")
                break
            }
        }
        let total = lock.withLock { () -> Int in
            sweep(keeping: Set(pending.map(\.name)))
            return bytes
        }
        AppLog.write(String(
            format: "prompt cache: wrote %d snapshots, %.0f MB in %.0f ms, %.1f GB on disk",
            pending.count, Double(written) / 1e6, Date().timeIntervalSince(start) * 1000, Double(total) / 1e9))
    }

    // MARK: - Index, under `lock`

    private var bytes: Int {
        rows.values.reduce(0) { $0 + $1.bytes } + states.values.reduce(0) { $0 + $1.bytes }
    }

    private func refresh() {
        let erasures = Self.erasureLock.withLock { Self.erasures }
        guard erasures != seenErasures else { return }
        seenErasures = erasures
        try? FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        scan()
    }

    /// Lists the folder again, removing what is damaged, unfinished, old or out of reach.
    private func scan() {
        rows.removeAll()
        states.removeAll()
        let files = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        for file in files {
            let parts = file.lastPathComponent.split(separator: ".").map(String.init)
            guard parts.count == 3, parts[2] == "safetensors", let header = try? Self.header(file) else {
                try? FileManager.default.removeItem(at: file)
                continue
            }
            let name = parts[0]
            if parts[1] == "rows" {
                let parent = header.metadata["parent"] ?? ""
                rows[name] = Rows(
                    count: Self.count(name), parent: parent.isEmpty ? nil : parent,
                    hasHead: header.metadata["head"] == "1", bytes: header.bytes)
            } else {
                states[name] = State(
                    count: Self.count(name), isRoot: header.metadata["root"] == "1",
                    bytes: header.bytes, used: Self.lastUse(of: file))
            }
        }
        sweep(keeping: [])
    }

    /// Snapshots go when they are out of reach or old, when a kept one continues them - a
    /// conversation starts from its last turn - and, the least recently used first, when the
    /// folder is over its limit; then the rows no snapshot reads.
    private func sweep(keeping kept: Set<String>) {
        var continued = Set<String>()
        for name in kept { continued.formUnion((chain(name) ?? []).dropLast()) }
        for (name, state) in states {
            let isReplaced = continued.contains(name) && !kept.contains(name) && !state.isRoot
            if chain(name) == nil || isReplaced || state.used.timeIntervalSinceNow < -Self.shelfLife {
                remove(name, "state")
            }
        }
        // A quarter of what is free: the cache is never what fills the disk.
        let free = (try? directory.resourceValues(forKeys: [.volumeAvailableCapacityKey]))?
            .volumeAvailableCapacity ?? 0
        removeUnreadRows()
        let limit = min(byteLimit, (free + bytes) / 4)
        while bytes > limit, let oldest = states.min(by: { $0.value.used < $1.value.used })?.key {
            remove(oldest, "state")
            removeUnreadRows()
        }
    }

    private func removeUnreadRows() {
        let read = states.keys.reduce(into: Set<String>()) { $0.formUnion(chain($1) ?? []) }
        for name in rows.keys where !read.contains(name) { remove(name, "rows") }
    }

    private func remove(_ name: String, _ part: String) {
        if part == "rows" { rows[name] = nil } else { states[name] = nil }
        try? FileManager.default.removeItem(at: url(name, part))
    }

    private func chain(_ name: String) -> [String]? { Self.chain(name, in: rows) }

    /// The rows files that make up `name`, from the first token on; nil when one is missing.
    private static func chain(_ name: String, in rows: [String: Rows]) -> [String]? {
        var chain = [String]()
        var next: String? = name
        while let name = next {
            // A parent is shorter than its child, so a file that says otherwise ends here.
            guard let entry = rows[name], entry.count < chain.last.map({ count($0) }) ?? .max else { return nil }
            chain.append(name)
            next = entry.parent
        }
        return chain.reversed()
    }

    private func url(_ name: String, _ part: String) -> URL {
        directory.appending(path: "\(name).\(part).safetensors")
    }

    // MARK: - Names

    /// The names of the first `counts` tokens, which are in ascending order.
    private static func names(_ tokens: [Int], counts: [Int]) -> [String] {
        var hash = SHA256()
        var from = 0
        return counts.map { count in
            tokens[from ..< count].map { Int32(truncatingIfNeeded: $0).littleEndian }
                .withUnsafeBytes { hash.update(bufferPointer: $0) }
            from = count
            return "\(count)-\(hex(hash.finalize()))"
        }
    }

    private static func count(_ name: String) -> Int {
        Int(name.prefix { $0 != "-" }) ?? 0
    }

    private static func hex(_ digest: SHA256.Digest) -> String {
        digest.prefix(16).map { String(format: "%02x", $0) }.joined()
    }

    private static func lastUse(of url: URL) -> Date {
        let values = try? FileManager.default.attributesOfItem(atPath: url.path)
        return values?[.modificationDate] as? Date ?? .distantPast
    }

    // MARK: - Caches

    fileprivate struct Layout: Codable {
        struct Cache: Codable {
            let type: String
            let meta: [String]
            /// For each array of the cache's state, the axis its tokens are on, or nil for
            /// one that is the state after the last token.
            let axes: [Int?]
        }
        let target: [Cache]
        let head: [Cache]
    }

    /// Nil when a cache is of a kind that is not known to be rows or a state of `rows` tokens.
    private static func layout(_ caches: [any KVCache], rows: Int) -> [Layout.Cache]? {
        func axes(_ cache: any KVCache) -> [Int?]? {
            if cache is MambaCache { return cache.state.map { _ in nil } }
            if let list = cache as? CacheList {
                guard let count = list.metaState.first.flatMap(Int.init) else { return nil }
                var all = [Int?]()
                for index in 0 ..< count {
                    guard let child = axes(list[index]) else { return nil }
                    all += child
                }
                return all
            }
            guard type(of: cache) == KVCacheSimple.self || cache is any AuxiliaryKVCache else { return nil }
            var all = [Int?]()
            for array in cache.state {
                guard array.ndim == 3 || array.ndim == 4, array.dim(array.ndim - 2) == rows else { return nil }
                all.append(array.ndim - 2)
            }
            return all
        }
        var layout = [Layout.Cache]()
        for cache in caches {
            guard let type = (Swift.type(of: cache) as? BaseKVCache.Type)?.serializedClassName,
                ["MambaCache", "CacheList", "KVCache"].contains(type), let axes = axes(cache)
            else { return nil }
            layout.append(Layout.Cache(type: type, meta: cache.metaState, axes: axes))
        }
        return layout
    }

    // MARK: - Files

    private enum Failure: LocalizedError {
        case malformed
        case unsupported(DType)

        var errorDescription: String? {
            switch self {
            case .malformed: return "the file is damaged"
            case .unsupported(let type): return "\(type) arrays are not supported"
            }
        }
    }

    /// The metadata of a safetensors file whose size is what its header says.
    private static func header(_ url: URL) throws -> (metadata: [String: String], bytes: Int) {
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        guard let prefix = try file.read(upToCount: 8), prefix.count == 8 else { throw Failure.malformed }
        let length = prefix.reversed().reduce(UInt64(0)) { $0 << 8 | UInt64($1) }
        guard length < 1 << 24, let data = try file.read(upToCount: Int(length)), data.count == Int(length),
            let header = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { throw Failure.malformed }
        var end = 0
        for (name, value) in header where name != "__metadata__" {
            guard let offsets = (value as? [String: Any])?["data_offsets"] as? [Int], offsets.count == 2
            else { throw Failure.malformed }
            end = max(end, offsets[1])
        }
        let size = Int(try file.seekToEnd())
        guard size == 8 + Int(length) + end else { throw Failure.malformed }
        return (header["__metadata__"] as? [String: String] ?? [:], size)
    }

    /// Written here and not by mlx, whose `save` holds its evaluation lock to the last byte:
    /// a request that came meanwhile would wait for the disk.
    private static func write(_ arrays: [String: MLXArray], metadata: [String: String], to url: URL) throws -> Int {
        let types: [DType: String] = [
            .bfloat16: "BF16", .float16: "F16", .float32: "F32", .int32: "I32", .uint32: "U32",
        ]
        var header: [String: Any] = ["__metadata__": metadata]
        var end = 0
        let ordered = arrays.sorted { $0.key < $1.key }
        for (name, array) in ordered {
            guard let type = types[array.dtype] else { throw Failure.unsupported(array.dtype) }
            header[name] = ["dtype": type, "shape": array.shape, "data_offsets": [end, end + array.nbytes]]
            end += array.nbytes
        }
        var head = try JSONSerialization.data(withJSONObject: header, options: .sortedKeys)
        head.append(Data(repeating: 0x20, count: (8 - head.count % 8) % 8))

        let files = FileManager.default
        let draft = url.appendingPathExtension("part")
        try? files.removeItem(at: draft)
        guard files.createFile(atPath: draft.path, contents: nil, attributes: [.posixPermissions: 0o600])
        else { throw CocoaError(.fileWriteUnknown) }
        do {
            let file = try FileHandle(forWritingTo: draft)
            defer { try? file.close() }
            try file.write(contentsOf: withUnsafeBytes(of: UInt64(head.count).littleEndian) { Data($0) })
            try file.write(contentsOf: head)
            for (_, array) in ordered {
                try withExtendedLifetime(array) {
                    try file.write(contentsOf: array.asData(access: .noCopyIfContiguous).data)
                }
            }
            try file.synchronize()
        } catch {
            try? files.removeItem(at: draft)
            throw error
        }
        guard rename(draft.path, url.path) == 0 else { throw CocoaError(.fileWriteUnknown) }
        return 8 + head.count + end
    }
}

extension MLXArray {
    /// The rows from `start` to the last along `axis`, the second to last of 3 or 4.
    fileprivate func take(from start: Int, axis: Int) -> MLXArray {
        start == 0 ? self : self[.ellipsis, start..., 0...]
    }
}
