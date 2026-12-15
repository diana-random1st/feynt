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
/// Greedy decoding of a model the Metal decoder runs (Qwen4) decodes there: the prefill stops
/// one token short and the decoder forwards the last token, then each next one, with the
/// same tokens and caches as mlx. On repeated text it verifies a guess from the whole
/// prompt alongside the known token. `FEYNT_METAL_ROUNDS=0` keeps single steps on Metal,
/// and `FEYNT_METAL_DECODE=0` decodes the same way on mlx.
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

    /// Off with `FEYNT_METAL_DECODE=0`: the A/B switch against mlx's decode.
    private static let metalEnabled =
        ProcessInfo.processInfo.environment["FEYNT_METAL_DECODE"] != "0"
    private static let roundsEnabled =
        ProcessInfo.processInfo.environment["FEYNT_METAL_ROUNDS"] != "0"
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

    init(model: any LanguageModel, prefixCache: PrefixCache) {
        self.model = model
        self.prefixCache = prefixCache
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

    /// Permanently stop this generator for model unload, waiting for any active worker thread
    /// to finish draining GPU work and dropping all cached snapshots and Metal buffers.
    func shutdown() async {
        stateLock.withLock {
            closed = true
            if state != .idle {
                state = .clearRequested
            }
        }
        await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                self.generationLock.lock()
                self.clearCaches()
                self.generationLock.unlock()
                continuation.resume()
            }
        }
    }

    private func clearCaches() {
        prefixCache.clear()
        rootCache.clear()
        metalStorage?.clear()
    }

    /// The model's Metal decoder, nil when it has none. Built on first use, after the engine
    /// has finished changing the model's layers.
    private var metalDecoder: Qwen4ExpMetalGreedyDecoder? {
        if !metalChecked {
            metalChecked = true
            metalStorage = Qwen4ExpMetalGreedyDecoder(model: model)
            if metalStorage != nil {
                AppLog.write("plain: greedy decode on \(Self.metalEnabled ? "Metal" : "mlx (FEYNT_METAL_DECODE=0)")")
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
            if shouldClear { clearCaches() }
        }
        func cancelled() -> Bool {
            isCancelled() || stateLock.withLock { closed || state == .clearRequested }
        }

        let start = Date()
        var statistics = Statistics()
        guard !cancelled() else { return statistics }
        var cache: [KVCache]
        var prefilled = 0

        // A conversation's own entries start at or past its root, so the root is only asked
        // when they miss - each hit copies the caches.
        if let restored = prefixCache.lookup(prompt: prompt) ?? rootCache.lookup(prompt: prompt) {
            cache = restored.target
            prefilled = restored.tokenCount
            statistics.reusedPromptTokens = restored.tokenCount
        } else {
            cache = try model.newCache(parameters: nil)
        }

        // Snapshots first, then the rest of the prompt: an entry cannot be trimmed back to a
        // boundary afterwards, so the prefill is split at each one. The iterator forwards its
        // whole input into the cache and samples one token it never feeds, so after it the
        // cache holds exactly the prompt up to `stop`.
        var stops = checkpoints + [root].compactMap { $0 }
        if prompt.count >= DFlashSpeculativeGenerator.minimumCachedPrompt {
            stops.append(prompt.count - DFlashSpeculativeGenerator.snapshotSlack)
        }
        for stop in Set(stops.filter { $0 > prefilled && $0 < prompt.count }).sorted() {
            guard !cancelled() else { return statistics }
            _ = try TokenIterator(
                input: Self.input(Array(prompt[prefilled ..< stop])), model: model, cache: cache,
                processor: nil, sampler: ArgMaxSampler(), prefill: parameters.prefill,
                maxTokens: 0)
            eval(cache.flatMap(\.state))
            guard !cancelled() else { return statistics }
            (stop == root ? rootCache : prefixCache).store(
                tokens: Array(prompt[..<stop]), target: cache, drafter: [], context: MLXArray(0))
            prefilled = stop
        }

        var emitted: [Int] = []
        func hand(_ token: Int) -> Bool {
            guard !cancelled() else { return false }
            // The prefill is evaluated lazily and only waited on here, with the first token.
            if emitted.isEmpty { statistics.prefillSeconds = Date().timeIntervalSince(start) }
            emitted.append(token)
            onToken(token)
            return !stopTokens.contains(token) && !cancelled()
        }

        // Each token handed out has already been forwarded into the cache - mlx's iterator
        // samples one ahead, the Metal decoder keeps the next step queued - so the cache ends
        // holding the prompt plus every token handed out, the stop token included.
        guard !cancelled() else { return statistics }
        let greedy = parameters.temperature == 0 && parameters.processor() == nil
        if greedy, prefilled < prompt.count, let metal = metalDecoder {
            let last = prompt.count - 1
            if prefilled < last {
                guard !cancelled() else { return statistics }
                _ = try TokenIterator(
                    input: Self.input(Array(prompt[prefilled ..< last])), model: model,
                    cache: cache, processor: nil, sampler: ArgMaxSampler(),
                    prefill: parameters.prefill, maxTokens: 0)
                eval(cache.flatMap(\.state))
            }
            guard !cancelled() else { return statistics }
            if Self.metalEnabled {
                // Earlier occurrences can be in a prefix restored from a prior turn.
                statistics.metal = try metal.generate(
                    cache: cache, token: prompt[last], context: Self.roundsEnabled ? prompt : nil,
                    maxTokens: parameters.maxTokens, onToken: hand)
            }
            if statistics.metal == nil, !cancelled() {
                try decode(
                    Self.input([prompt[last]]), cache: cache, parameters: parameters,
                    isCancelled: cancelled, hand: hand)
            }
        } else if prefilled < prompt.count {
            try decode(
                Self.input(Array(prompt[prefilled...])), cache: cache, parameters: parameters,
                isCancelled: cancelled, hand: hand)
        }
        statistics.tokens = emitted.count
        statistics.seconds = Date().timeIntervalSince(start)

        if !emitted.isEmpty, Self.heldTokens(cache) == prompt.count + emitted.count, !cancelled() {
            prefixCache.store(tokens: prompt + emitted, target: cache, drafter: [], context: MLXArray(0))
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
