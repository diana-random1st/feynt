import DFlashKit
import Foundation
import MLX
import MLXLMCommon

/// Plain decoding - one target forward per token - that starts from the longest prompt prefix
/// it has already computed.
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
final class CachedPlainGenerator: @unchecked Sendable {
    struct Statistics {
        var tokens = 0
        var reusedPromptTokens = 0
        var prefillSeconds: Double = 0
        var seconds: Double = 0
    }

    private let model: any LanguageModel
    let prefixCache: PrefixCache
    /// System prompts, one per agent or chat that has been talking to this model lately.
    let rootCache = PrefixCache(slots: 2, byteLimit: 4 << 30)

    init(model: any LanguageModel, prefixCache: PrefixCache) {
        self.model = model
        self.prefixCache = prefixCache
    }

    func clear() {
        prefixCache.clear()
        rootCache.clear()
    }

    /// Generates into `onToken` until a stop token, `maximumTokens`, or cancellation; a stop
    /// token is handed over too, as the DFlash loop does.
    func generate(
        prompt: [Int], root: Int?, checkpoints: [Int], parameters: GenerateParameters,
        stopTokens: Set<Int>, isCancelled: () -> Bool, onToken: (Int) -> Void
    ) throws -> Statistics {
        let start = Date()
        var statistics = Statistics()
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
            _ = try TokenIterator(
                input: Self.input(Array(prompt[prefilled ..< stop])), model: model, cache: cache,
                processor: nil, sampler: ArgMaxSampler(), prefill: parameters.prefill,
                maxTokens: 0)
            eval(cache.flatMap(\.state))
            (stop == root ? rootCache : prefixCache).store(
                tokens: Array(prompt[..<stop]), target: cache, drafter: [], context: MLXArray(0))
            prefilled = stop
        }

        var iterator = try TokenIterator(
            input: Self.input(Array(prompt[prefilled...])), model: model, cache: cache,
            processor: parameters.processor(), sampler: parameters.sampler(),
            prefill: parameters.prefill, maxTokens: parameters.maxTokens)

        // Each token `next()` returns has already been forwarded into the cache - the
        // iterator samples one ahead - so the cache ends holding the prompt plus every token
        // handed out, the stop token included.
        var emitted: [Int] = []
        while !isCancelled(), let token = iterator.next() {
            // The prefill is evaluated lazily and only waited on here, with the first token.
            if emitted.isEmpty { statistics.prefillSeconds = Date().timeIntervalSince(start) }
            emitted.append(token)
            onToken(token)
            if stopTokens.contains(token) { break }
        }
        statistics.tokens = emitted.count
        statistics.seconds = Date().timeIntervalSince(start)

        let transcript = prompt + emitted
        if emitted.count > 0, Self.heldTokens(cache) == transcript.count {
            prefixCache.store(tokens: transcript, target: cache, drafter: [], context: MLXArray(0))
        }
        return statistics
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
