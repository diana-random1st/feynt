import DFlashKit
import Foundation
import MLX
import MLXLMCommon

/// Target-only decoding from the longest prompt prefix already computed.
///
/// A model without a drafter used to fall through to the library's generation loop, which
/// prefills every request from the first token. An agent re-sends its whole transcript on every
/// turn, and pi's starts with a 28k-token system prompt: each turn on Qwen4 spent about 63 s
/// prefilling text it had prefilled the turn before, for a 30-token tool call.
///
/// The cache is the one the DFlash loop keeps, because the target is the same hybrid: its
/// gated-delta layers cannot be rewound, so an entry is reusable only at exactly its length,
/// and where entries sit decides whether they are ever hit. Each request leaves them at:
///
/// - `root`, the end of the system prompt, which lets a new session of the same agent skip its
///   28k tokens. Roots live in a cache of their own: a turn leaves up to three entries, and in
///   the shared one the root of a conversation was evicted within three turns;
/// - the caller's `checkpoints` - the start of the last message, which survives a client that
///   rewrites or drops it next turn. pi's context-mode extension does that with the note it
///   injects into the first request only, and without this boundary every second turn missed
///   and re-prefilled everything;
/// - a few tokens short of the prompt's end (`snapshotSlack`), below the assistant header the
///   next turn renders differently, as the DFlash loop places it;
/// - the end of the reply, since the next turn's prompt contains it.
///
/// Qwen4 reads the prompt in chunks of 2048 and keeps the state at each of those places on the
/// way, so they cost it nothing; another model stops its prefill at each. With a
/// ``SnapshotStore`` the entries are also written to disk once the conversation pauses, and a
/// prompt they cover further than memory does starts from there: after a restart or an idle
/// unload the same 28k tokens come back in under a second instead of twenty.
///
/// Greedy decoding of a model the Metal decoder runs (Qwen4) decodes there: the prefill stops
/// one token short and the decoder forwards the last token, then each next one, with the
/// same tokens and caches as mlx. On repeated text it verifies a guess from the whole
/// prompt alongside the known token. `FEYNT_METAL_ROUNDS=0` keeps single steps on Metal,
/// and `FEYNT_METAL_DECODE=0` decodes the same way on mlx.
///
/// With the model's MTP head the decoder also verifies the head's draft of the next token
/// where the prompt has no guess. The head reads what the target computed for every token,
/// so its state follows the caches: through each prefill, into every snapshot beside the
/// target's, and through the reply. A reply mlx decodes - a sampled one - leaves the head
/// behind, and that conversation goes on without its drafts until it misses the cache.
/// `FEYNT_METAL_HEAD=0` keeps the rounds on the prompt's guesses alone.
final class CachedPlainGenerator: @unchecked Sendable {
    struct Statistics {
        var tokens = 0
        var reusedPromptTokens = 0
        var prefillSeconds: Double = 0
        var seconds: Double = 0
        /// Counts for this request, nil when it decoded on mlx.
        var metal: Qwen4ExpMetalGreedyDecoder.Rounds?
    }

    private let model: any LanguageModel
    let prefixCache: PrefixCache
    /// System prompts, one per agent or chat that has been talking to this model lately.
    let rootCache = PrefixCache(slots: 2, byteLimit: 4 << 30)
    /// The same entries on disk, for after a restart or an unload; nil when turned off.
    private let disk: SnapshotStore?
    /// Entries stored since the last write to `disk`, and which request each is of.
    private var unsaved = [(tokens: [Int], isRoot: Bool, request: Int)]()
    private var request = 0
    /// Where `disk` is written, one write at a time.
    private let saver = DispatchQueue(label: "feynt.prompt-cache", qos: .utility)
    /// How long after a reply its entries are written: a tool call's next turn comes sooner
    /// and replaces them.
    private static let saveDelay: TimeInterval = 20

    /// Qwen4's prompt tokens per forward.
    private static let prefillStep = 2048
    /// A message that starts closer than this to the restored entry gets none of its own.
    private static let nearestCheckpoint = 32
    /// How many tokens an entry on disk must save over the one in memory.
    private static let nearestDiskEntry = 256

    /// Off with `FEYNT_METAL_DECODE=0`: the A/B switch against mlx's decode.
    private static let metalEnabled =
        ProcessInfo.processInfo.environment["FEYNT_METAL_DECODE"] != "0"
    private static let roundsEnabled =
        ProcessInfo.processInfo.environment["FEYNT_METAL_ROUNDS"] != "0"
    /// Off with `FEYNT_METAL_HEAD=0`: the A/B switch against rounds without the head's drafts.
    private static let headEnabled =
        ProcessInfo.processInfo.environment["FEYNT_METAL_HEAD"] != "0"
    /// The model's MTP head and the tokens it drafts over besides the commonest, or nil.
    private let drafter: (any MTPDrafterModel)?
    private let draftExtraTokens: [Int]
    /// The head when no switch turns off what runs it: rounds on the Metal decoder.
    private var activeDrafter: (any MTPDrafterModel)? {
        Self.metalEnabled && Self.roundsEnabled && Self.headEnabled ? drafter : nil
    }
    /// Whether the model came with its MTP head and no switch turns it off; whether the
    /// decoder can run it is known with the first request.
    var hasHead: Bool { activeDrafter != nil }
    /// How the rounds on the head's drafts have gone up to a snapshot of the conversation's
    /// own, beside the snapshot's tokens, oldest first: a conversation whose replies the
    /// head does not draft keeps its rounds resting from one turn to the next, from
    /// whichever of its snapshots the next turn starts, instead of paying for the same
    /// misses at the start of each. Another conversation starts afresh.
    private var headRounds = [(tokens: [Int], rounds: Qwen4ExpDraftRounds)]()
    /// Twice the snapshots the prefix cache keeps: an entry outlives its snapshot by a
    /// few turns at most.
    private static let headRoundsLimit = 16
    /// More than both caches keep.
    private static let unsavedLimit = 16
    // A disconnected client can leave its worker draining while the next request starts.
    private let generationLock = NSRecursiveLock()
    // Separate from `generationLock` so `clear()` from another thread (such as `unload()`) flags
    // `.clearRequested` immediately instead of waiting for an active generation to finish.
    private let stateLock = NSLock()
    private enum State { case idle, generating, clearRequested }
    private var state = State.idle
    private var closed = false
    /// The `clear()` calls that found no request running and wait for `generationLock`.
    private var pendingClears = 0
    /// Whether `shutdown()` has closed this generator: a request that has not started is
    /// rejected from here on.
    var isClosed: Bool { stateLock.withLock { closed } }
    private var metalChecked = false
    private var metalStorage: Qwen4ExpMetalGreedyDecoder?

    init(
        model: any LanguageModel, prefixCache: PrefixCache,
        drafter: (any MTPDrafterModel)? = nil, draftExtraTokens: [Int] = [],
        disk: SnapshotStore? = nil
    ) {
        self.model = model
        self.prefixCache = prefixCache
        self.disk = disk
        self.drafter = drafter
        self.draftExtraTokens = draftExtraTokens
    }

    func clear() {
        // Counted under `stateLock` before the wait for `generationLock`: a request that takes
        // the lock first starts cancelled, instead of running to its end while this waits.
        let deferred = stateLock.withLock { () -> Bool in
            guard state == .idle else {
                state = .clearRequested
                return true
            }
            pendingClears += 1
            return false
        }
        if deferred { return }
        generationLock.lock()
        defer { generationLock.unlock() }
        let shouldClearNow = stateLock.withLock { () -> Bool in
            pendingClears -= 1
            guard state == .idle else {
                state = .clearRequested
                return false
            }
            return true
        }
        if shouldClearNow {
            clearCaches()
        }
    }

    /// Builds what the first request would wait about 0.4 s for. Once the engine has finished
    /// changing the model's layers.
    func prepare() {
        generationLock.lock()
        defer { generationLock.unlock() }
        guard Self.metalEnabled, !isClosed else { return }
        metalDecoder?.prepare()
    }

    /// Permanently stop this generator for model unload, waiting for any active worker thread
    /// to finish draining GPU work, writing the snapshots to disk and dropping them and all
    /// Metal buffers.
    func shutdown() async {
        stateLock.withLock {
            closed = true
            if state != .idle {
                state = .clearRequested
            }
        }
        await withCheckedContinuation { continuation in
            saver.async(qos: .userInitiated, flags: .enforceQoS) {
                self.generationLock.lock()
                let pending = self.takeUnsaved()
                self.clearCaches()
                self.generationLock.unlock()
                self.disk?.write(pending)
                continuation.resume()
            }
        }
    }

    /// Writes the entries of the last requests to disk once no request has come for `delay`.
    private func saveLater() {
        guard disk != nil, !unsaved.isEmpty else { return }
        let last = request
        saver.asyncAfter(deadline: .now() + Self.saveDelay) { [weak self] in
            // A request that is running saves after itself.
            guard let self, self.generationLock.try() else { return }
            let pending = self.request == last ? self.takeUnsaved() : []
            self.generationLock.unlock()
            self.disk?.write(pending)
        }
    }

    /// What of `unsaved` is worth writing and still in memory: the system prompts, the last
    /// request's entries, and the last entry of every other conversation. Under
    /// `generationLock`; the write itself needs no lock.
    private func takeUnsaved() -> [SnapshotStore.Pending] {
        guard let disk, !unsaved.isEmpty else { return [] }
        let taken = unsaved
        unsaved.removeAll()
        let wanted = taken.filter { entry in
            entry.isRoot || entry.request == request
                || !taken.contains {
                    $0.tokens.count > entry.tokens.count && $0.tokens.starts(with: entry.tokens)
                }
        }
        return disk.prepare(
            wanted.compactMap { entry in
                // A lookup leaves the prompt's last token out.
                let cache = entry.isRoot ? rootCache : prefixCache
                guard let held = cache.lookup(prompt: entry.tokens + [0]),
                    held.tokenCount == entry.tokens.count
                else { return nil }
                let snapshot = SnapshotStore.Snapshot(
                    tokenCount: held.tokenCount, target: held.target, drafter: held.drafter,
                    context: held.context)
                return (entry.tokens, snapshot, entry.isRoot)
            })
    }

    private func clearCaches() {
        prefixCache.clear()
        rootCache.clear()
        unsaved.removeAll()
        headRounds.removeAll()
        metalStorage?.clear()
    }

    /// The model's Metal decoder, nil when it has none. Built on first use, after the engine
    /// has finished changing the model's layers.
    private var metalDecoder: Qwen4ExpMetalGreedyDecoder? {
        if !metalChecked {
            metalChecked = true
            metalStorage = Qwen4ExpMetalGreedyDecoder(
                model: model, drafter: activeDrafter, draftExtraTokens: draftExtraTokens)
            if let metal = metalStorage {
                let head =
                    drafter == nil
                    ? ""
                    : metal.drafts
                        ? ", with the MTP head's drafts"
                        : activeDrafter != nil
                            ? ", the MTP head does not run on the decoder"
                            : Self.headEnabled
                                ? ", without the MTP head, which drafts for Metal's rounds"
                                : ", without the MTP head (FEYNT_METAL_HEAD=0)"
                AppLog.write(
                    "plain: greedy decode on \(Self.metalEnabled ? "Metal" : "mlx (FEYNT_METAL_DECODE=0)")\(head)")
            }
        }
        return metalStorage
    }

    /// Generates into `onToken` until a stop token, `maximumTokens`, or cancellation; a stop
    /// token is handed over too, as the DFlash loop does.
    func generate(
        prompt: [Int], root: Int?, checkpoints: [Int], parameters: GenerateParameters,
        stopTokens: Set<Int>, isCancelled: () -> Bool, onToken: (Int) -> Void
    ) throws -> Statistics {
        generationLock.lock()
        defer { generationLock.unlock() }
        try stateLock.withLock {
            guard !closed, state == .idle else { throw CancellationError() }
            // A `clear()` that found this idle and is waiting for the lock stops this request
            // as it would have a moment later.
            state = pendingClears > 0 ? .clearRequested : .generating
        }
        defer {
            let shouldClear = stateLock.withLock {
                defer { state = .idle }
                return closed || state == .clearRequested
            }
            // `shutdown()` is waiting for the lock and clears after it has saved.
            if shouldClear, !stateLock.withLock({ closed }) { clearCaches() }
            saveLater()
        }
        request += 1
        func cancelled() -> Bool {
            isCancelled() || stateLock.withLock { closed || state == .clearRequested }
        }

        let start = Date()
        var statistics = Statistics()
        guard !cancelled() else { return statistics }
        var cache: [KVCache]
        var prefilled = 0
        // The decoder when it drafts with the head, and the head's state while it continues
        // `cache`: from a snapshot taken with it or from empty caches, and until something
        // is read into the cache that the head does not follow.
        let heading = metalDecoder.flatMap { $0.drafts ? $0 : nil }
        var head: Qwen4ExpDraftState?

        // A conversation's own entries start at or past its root, so the root is only asked
        // when they miss - each hit copies the caches, to generate into.
        var own = prefixCache.lookup(prompt: prompt)
        var rooted = own == nil ? rootCache.lookup(prompt: prompt) : nil
        // A few hundred tokens are read again as fast as a snapshot is.
        let inMemory = own?.tokenCount ?? rooted?.tokenCount ?? 0
        if let read = disk?.load(prompt: prompt, longerThan: inMemory + Self.nearestDiskEntry) {
            let held = read.snapshot
            (read.isRoot ? rootCache : prefixCache).store(
                tokens: Array(prompt[..<held.tokenCount]), target: held.target,
                drafter: held.drafter, context: held.context)
            own = read.isRoot ? nil : prefixCache.lookup(prompt: prompt)
            rooted = read.isRoot ? rootCache.lookup(prompt: prompt) : nil
        }
        if let restored = own ?? rooted {
            cache = restored.target
            prefilled = restored.tokenCount
            statistics.reusedPromptTokens = restored.tokenCount
            head = heading?.makeDraftState(caches: restored.drafter, streams: restored.context)
            // A root is where conversations start: what one of them learnt stays with it.
            if own != nil {
                let held = prompt[..<prefilled]
                head?.rounds =
                    headRounds.last { $0.tokens.count == prefilled && $0.tokens[...] == held }?
                    .rounds
            }
        } else {
            cache = try model.newCache(parameters: nil)
            head = heading?.makeDraftState()
        }

        // The iterator forwards its whole input into the cache and samples one token it never
        // feeds.
        func read(_ tokens: [Int]) throws {
            _ = try TokenIterator(
                input: Self.input(tokens), model: model, cache: cache, processor: nil,
                sampler: ArgMaxSampler(), prefill: parameters.prefill, maxTokens: 0)
            eval(cache.flatMap(\.state))
        }
        // An entry for `tokens`, which `held` holds, with the head's state beside it when
        // it holds a row for each of them but the last; and, for the conversation's own
        // entry, what the rounds on the head's drafts have learnt so far. A root is where
        // other conversations start.
        func snapshot(
            _ tokens: [Int], _ held: [KVCache], _ head: Qwen4ExpDraftState?, root: Bool = false
        ) {
            let state = head.flatMap { $0.rows == tokens.count - 1 ? $0 : nil }
            let kept = state?.snapshot
            (root ? rootCache : prefixCache).store(
                tokens: tokens, target: held,
                drafter: kept?.caches.compactMap { $0 as? BaseKVCache } ?? [],
                context: kept?.streams ?? MLXArray(0))
            if disk != nil {
                unsaved.removeAll { $0.tokens == tokens }
                unsaved.append((tokens, root, request))
                if unsaved.count > Self.unsavedLimit { unsaved.removeFirst() }
            }
            guard !root else { return }
            headRounds.removeAll { $0.tokens == tokens }
            if kept != nil, let rounds = state?.rounds {
                headRounds.append((tokens, rounds))
                if headRounds.count > Self.headRoundsLimit { headRounds.removeFirst() }
            }
        }

        // The entry short of the prompt's end waits for the first token: copying it takes 10-20
        // ms that the reply does not need. Kept on every way out, also when none comes.
        var waiting: (() -> Void)?
        func keepWaiting() {
            waiting?()
            waiting = nil
        }
        defer { keepWaiting() }

        let tail = prompt.count - DFlashSpeculativeGenerator.snapshotSlack
        var stops = checkpoints + [root].compactMap { $0 }
        if prompt.count >= DFlashSpeculativeGenerator.minimumCachedPrompt {
            // An entry this close to the one restored would save the next turn a few tokens,
            // and splits this one's prefill: a message starts one token past the reply's end.
            stops.removeAll { $0 != root && $0 - prefilled < Self.nearestCheckpoint && $0 >= prefilled }
            stops.append(tail)
        }
        stops = Set(stops.filter { $0 > prefilled && $0 < prompt.count }).sorted()
        if let metal = metalDecoder, prefilled < prompt.count - 1 {
            // Qwen4 keeps the state at each boundary while it reads on, so the whole prompt
            // but its last token is one prefill.
            let from = prefilled
            do {
                let follows = try metal.prefill(
                    tokens: Array(prompt[from ..< (prompt.count - 1)]), cache: cache, draft: head,
                    checkpoints: stops.map { $0 - from },
                    stepSize: parameters.prefill.stepSize ?? Self.prefillStep, isCancelled: cancelled
                ) { kept in
                    guard !cancelled() else { return }
                    let stop = from + kept.count
                    let keep = {
                        snapshot(Array(prompt[..<stop]), kept.cache, kept.draft, root: stop == root)
                    }
                    // Only there is no chunk left to read, which would have to copy the caches
                    // this holds.
                    if stop == tail { waiting = keep } else { keep() }
                }
                if !follows { head = nil }
            } catch is CancellationError {
                return statistics
            }
            prefilled = prompt.count - 1
        } else if metalDecoder == nil {
            // Snapshots first, then the rest of the prompt: an entry cannot be trimmed back
            // to a boundary afterwards, so the prefill is split at each one, and after each
            // part the cache holds exactly the prompt up to `stop`.
            for stop in stops {
                guard !cancelled() else { return statistics }
                try read(Array(prompt[prefilled ..< stop]))
                guard !cancelled() else { return statistics }
                snapshot(Array(prompt[..<stop]), cache, nil, root: stop == root)
                prefilled = stop
            }
        }

        var emitted: [Int] = []
        func hand(_ token: Int) -> Bool {
            guard !cancelled() else { return false }
            // The prefill is evaluated lazily and only waited on here, with the first token.
            if emitted.isEmpty {
                statistics.prefillSeconds = Date().timeIntervalSince(start)
            }
            emitted.append(token)
            onToken(token)
            keepWaiting()
            return !stopTokens.contains(token) && !cancelled()
        }

        // Each token handed out has already been forwarded into the cache - mlx's iterator
        // samples one ahead, the Metal decoder keeps the next step queued - so the cache ends
        // holding the prompt plus every token handed out, the stop token included.
        guard !cancelled() else { return statistics }
        let greedy = parameters.temperature == 0 && parameters.processor() == nil
        if greedy, prefilled < prompt.count, let metal = metalDecoder {
            let last = prompt.count - 1
            guard !cancelled() else { return statistics }
            if Self.metalEnabled {
                // Earlier occurrences can be in a prefix restored from a prior turn.
                statistics.metal = try metal.generate(
                    cache: cache, token: prompt[last], context: Self.roundsEnabled ? prompt : nil,
                    draft: head, maxTokens: parameters.maxTokens, onToken: hand)
            }
            if statistics.metal == nil, !cancelled() {
                head = nil
                keepWaiting()
                try decode(
                    Self.input([prompt[last]]), cache: cache, parameters: parameters,
                    isCancelled: cancelled, hand: hand)
            }
        } else if prefilled < prompt.count {
            head = nil
            keepWaiting()
            try decode(
                Self.input(Array(prompt[prefilled...])), cache: cache, parameters: parameters,
                isCancelled: cancelled, hand: hand)
        }
        statistics.tokens = emitted.count
        statistics.seconds = Date().timeIntervalSince(start)

        if !emitted.isEmpty, Self.heldTokens(cache) == prompt.count + emitted.count, !cancelled() {
            snapshot(prompt + emitted, cache, head)
        }
        return statistics
    }

    /// mlx's decode of `input`, the rest of the prompt, until `hand` returns false.
    private func decode(
        _ input: LMInput, cache: [KVCache], parameters: GenerateParameters,
        isCancelled: () -> Bool, hand: (Int) -> Bool
    ) throws {
        var iterator = try TokenIterator(
            input: input, model: model, cache: cache, processor: parameters.processor(),
            sampler: parameters.sampler(), prefill: parameters.prefill,
            maxTokens: parameters.maxTokens)
        while !isCancelled(), let token = iterator.next() {
            if !hand(token) { break }
        }
    }

    private static func input(_ tokens: [Int]) -> LMInput {
        LMInput(tokens: MLXArray(tokens.map { Int32($0) }))
    }

    /// Tokens in the attention caches - the linear-attention state has no position of its
    /// own - or nil when no layer reports one. Stored only when it matches what was handed
    /// out, so an iterator that ever stops sampling ahead costs a snapshot, not a wrong one.
    private static func heldTokens(_ cache: [KVCache]) -> Int? {
        for layer in cache {
            if let list = layer as? CacheList { return list[0].offset }
            if layer is KVCacheSimple { return layer.offset }
        }
        return nil
    }
}
