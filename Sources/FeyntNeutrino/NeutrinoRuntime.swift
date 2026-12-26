// The decode loop follows fermion-research 0.3.34 (Apache-2.0, Fermion Research). See NOTICE.

import CryptoKit
import Foundation

public struct NeutrinoFiles: Sendable {
    public var library: URL
    public var metallib: URL
    public var weights: URL
    public var draft: URL?
    public var tokenizer: URL
    /// Where the read tool lists and system messages are kept between launches; nil keeps none.
    public var cache: URL?

    public init(library: URL, metallib: URL, weights: URL, draft: URL?, tokenizer: URL, cache: URL? = nil) {
        self.library = library
        self.metallib = metallib
        self.weights = weights
        self.draft = draft
        self.tokenizer = tokenizer
        self.cache = cache
    }
}

public struct NeutrinoOptions: Sendable {
    public var maxTokens = 4096
    public var temperature: Float = 0
    public var topP: Float = 0.95
    public var effort = NeutrinoEffort.none
    public var toolsJSON: String?
    /// Off decodes one token at a time, the reference the drafts are checked against.
    public var drafting = true
    /// Most tokens of reasoning; nil derives it from the effort.
    var thinkingBudget: Int?

    public init() {}
}

public struct NeutrinoStats: Sendable, Equatable {
    public var promptTokens = 0
    public var cachedTokens = 0
    public var generatedTokens = 0
    public var readSeconds = 0.0
    public var decodeSeconds = 0.0
    public var draftMS = 0.0
    public var verifyMS = 0.0
    /// Passes over the whole model, and how many of them carried a draft.
    public var passes = 0
    public var draftPasses = 0
    public var headPasses = 0
    public var acceptedDrafts = 0
}

/// A loaded Neutrino-2 with one live conversation and snapshots of recent ones.
///
/// Not thread-safe: the caller runs one generation at a time.
public final class NeutrinoRuntime: @unchecked Sendable {
    private struct Snapshot {
        var tokens: [Int32] = []
        var used = 0
    }

    /// The tool list and system message, which survive a change of conversation.
    private static let systemSlot = 0
    /// The end of the history. Restoring it drops the last reply, reasoning included, at
    /// almost no cost, but only while its conversation is the live one.
    private static let turnSlot = 1
    private static let conversationSlots = [2, 3]

    private let library: NeutrinoLibrary
    private let prefixes: PrefixFiles?
    public let tokenizer: NeutrinoTokenizer
    public var hasDraft: Bool { library.hasDraft }
    public var contextLength: Int { library.contextLength }

    /// Tokens in the live cache, in order.
    private var cached: [Int32] = []
    private var snapshots: [Int: Snapshot] = [:]
    private var liveSlot: Int?
    private var clock = 0
    private var context = ContextDrafter()
    private var scheduler = DraftScheduler()

    public init(files: NeutrinoFiles, contextLength: Int) throws {
        tokenizer = try NeutrinoTokenizer(file: files.tokenizer)
        library = try NeutrinoLibrary(
            library: files.library, metallib: files.metallib, model: files.weights, draft: files.draft,
            contextLength: contextLength, cache: "k4v2")
        prefixes = files.cache.map { PrefixFiles(directory: $0, weights: files.weights) }
        // The first pass brings the weights into memory, half a second the first request
        // would otherwise wait.
        _ = try library.prefill([NeutrinoToken.system, NeutrinoToken.text], logits: false)
        library.reset()
    }

    public func prompt(messages: [NeutrinoMessage], options: NeutrinoOptions) -> NeutrinoPrompt {
        NeutrinoPrompt(
            messages: messages, toolsJSON: options.toolsJSON, effort: options.effort, tokenizer: tokenizer)
    }

    /// Generates a reply. Returns early, without an error, once `isCancelled` says so.
    public func generate(
        _ prompt: NeutrinoPrompt, options: NeutrinoOptions, isCancelled: () -> Bool,
        emit: (NeutrinoEvent) -> Void
    ) throws -> NeutrinoStats {
        var reply = NeutrinoReply(tokenizer: tokenizer, promptEnd: prompt.tokens.last)
        let stats = try tokens(prompt, options: options, isCancelled: isCancelled) { token, isHidden in
            if !isHidden { reply.consume(token).forEach(emit) }
        }
        reply.finish().forEach(emit)
        return stats
    }

    func tokens(
        _ prompt: NeutrinoPrompt, options: NeutrinoOptions, isCancelled: () -> Bool, emit: (Int32, Bool) -> Void
    ) throws -> NeutrinoStats {
        let started = Date()
        do {
            var stats = try decode(prompt, options: options, isCancelled: isCancelled, emit: emit)
            stats.decodeSeconds = Date().timeIntervalSince(started) - stats.readSeconds
            return stats
        } catch {
            // The cache may be between two tokens, and a stall frees every snapshot.
            if case NeutrinoError.stalled = error, !library.recover(timeout: 30) { throw error }
            forgetEverything()
            throw error
        }
    }

    private func forgetEverything() {
        library.reset()
        for slot in snapshots.keys { library.clear(slot: slot) }
        snapshots = [:]
        liveSlot = nil
        cached = []
        context.reset([])
    }

    // MARK: - Reading the prompt

    /// Puts the longest known beginning of the prompt into the live cache.
    private func reuse(_ prompt: [Int32], temperature: Float) {
        func begins(_ tokens: [Int32]) -> Bool {
            !tokens.isEmpty && tokens.count < prompt.count && prompt.starts(with: tokens)
        }
        clock += 1
        let live = begins(cached) && library.position == cached.count ? cached.count : 0
        let known = snapshots.filter { begins($1.tokens) && library.position(slot: $0) == $1.tokens.count }
            .sorted { ($0.value.tokens.count, $1.key) > ($1.value.tokens.count, $0.key) }
        for (slot, snapshot) in known where snapshot.tokens.count > live {
            guard library.restore(slot: slot), library.position == snapshot.tokens.count else { continue }
            cached = snapshot.tokens
            snapshots[slot]?.used = clock
            if slot == Self.systemSlot { liveSlot = nil }
            if Self.conversationSlots.contains(slot) { liveSlot = slot }
            context.reset(cached)
            return
        }
        if live > 0 { return }
        library.reset()
        // The turn snapshot leans on the cache that was just dropped.
        snapshots[Self.turnSlot] = nil
        library.clear(slot: Self.turnSlot)
        liveSlot = nil
        cached = []
        context.reset([])
        scheduler.startConversation(temperature: temperature)
    }

    /// Reads the tool list and system message from disk, where an earlier launch left them.
    private func loadPrefix(_ prefix: ArraySlice<Int32>) {
        guard let prefixes, let tokens = prefixes.load(prefix, into: Self.systemSlot, library: library),
            library.restore(slot: Self.systemSlot), library.position == tokens.count
        else { return }
        snapshots[Self.systemSlot] = Snapshot(tokens: tokens, used: clock)
        snapshots[Self.turnSlot] = nil
        liveSlot = nil
        cached = tokens
        context.reset(tokens)
    }

    private func save(slot: Int, full: Bool) -> Bool {
        guard library.save(slot: slot, full: full) else {
            snapshots[slot] = nil
            return false
        }
        snapshots[slot] = Snapshot(tokens: cached, used: clock)
        return true
    }

    /// Whether another full snapshot leaves the GPU 15% of its memory.
    private func fits(slot: Int) -> Bool {
        let memory = library.memory
        guard memory.budget > 0 else { return true }
        let need = 7040 * cached.count + 64 << 20 - library.bytes(slot: slot)
        return Double(memory.used + max(0, need)) <= 0.85 * Double(memory.budget)
    }

    private func saveTurn() {
        guard cached.count >= 8 else { return }
        _ = save(slot: Self.turnSlot, full: false)
        guard cached.count >= 64 else { return }
        let oldest = Self.conversationSlots.min { (snapshots[$0]?.used ?? 0) < (snapshots[$1]?.used ?? 0) }
        guard let slot = liveSlot ?? oldest else { return }
        if !fits(slot: slot) {
            for other in Self.conversationSlots where other != slot {
                library.clear(slot: other)
                snapshots[other] = nil
            }
        }
        guard fits(slot: slot) else { return }
        liveSlot = save(slot: slot, full: true) ? slot : nil
    }

    /// Reads up to `end` in pieces, so that a cancelled request stops within one of them.
    private func read(
        _ prompt: [Int32], to end: Int, logits: Bool, isCancelled: () -> Bool
    ) throws -> Int32? {
        var next: Int32?
        while cached.count < end {
            if isCancelled() { return nil }
            let piece = prompt[cached.count ..< min(end, cached.count + 2048)]
            next = try library.prefill(piece, logits: logits && piece.endIndex == end)
            cached += piece
            context.extend(piece)
        }
        return next
    }

    // MARK: - Decoding

    private func pick(_ argmax: Int32, _ sampling: Sampling, bansThinking: Bool) -> Int32 {
        guard bansThinking || sampling.temperature > 0 else { return argmax }
        let greedy = Sampling(temperature: 1e-3, topP: 1e-3)
        return Distribution(
            logits: library.logits, sampling: sampling.temperature > 0 ? sampling : greedy,
            excluding: bansThinking ? NeutrinoToken.thinking : nil
        ).sample()
    }

    private func decode(
        _ prompt: NeutrinoPrompt, options: NeutrinoOptions, isCancelled: () -> Bool, emit: (Int32, Bool) -> Void
    ) throws -> NeutrinoStats {
        var stats = NeutrinoStats()
        stats.promptTokens = prompt.tokens.count
        guard !prompt.tokens.isEmpty, prompt.tokens.count < contextLength, options.maxTokens > 0 else {
            throw NeutrinoError.failed("a prompt of \(prompt.tokens.count) tokens does not fit \(contextLength)")
        }
        let sampling = Sampling(temperature: options.temperature > 1e-5 ? options.temperature : 0, topP: options.topP)
        let sampled = sampling.temperature > 0

        let readStarted = Date()
        reuse(prompt.tokens, temperature: sampling.temperature)
        let keepsPrefix = prompt.fixedPrefix >= 512
        if keepsPrefix, cached.count < prompt.fixedPrefix { loadPrefix(prompt.tokens.prefix(prompt.fixedPrefix)) }
        stats.cachedTokens = cached.count
        if keepsPrefix, cached.count < prompt.fixedPrefix {
            _ = try read(prompt.tokens, to: prompt.fixedPrefix, logits: false, isCancelled: isCancelled)
            if !isCancelled(), fits(slot: Self.systemSlot), save(slot: Self.systemSlot, full: true) {
                prefixes?.store(cached, from: Self.systemSlot, library: library)
            }
        }
        let isOpened = prompt.historyEnd < prompt.tokens.count
        var argmax: Int32?
        if cached.count < prompt.historyEnd {
            argmax = try read(
                prompt.tokens, to: prompt.historyEnd, logits: sampled && !isOpened, isCancelled: isCancelled)
            if !isCancelled() { saveTurn() }
        }
        if isOpened {
            argmax = try read(prompt.tokens, to: prompt.tokens.count, logits: sampled, isCancelled: isCancelled)
        }
        stats.readSeconds = Date().timeIntervalSince(readStarted)
        guard let argmax, !isCancelled() else { return stats }

        var guide = ThinkingGuide(prompt: prompt, options: options, tokenizer: tokenizer)
        var pace = DraftPace(margin: library.lastMargin)
        /// The newest token, which is not in the cache yet.
        var last = pick(argmax, sampling, bansThinking: false)

        /// False when the reply is over.
        func accept(_ token: Int32, isHidden: Bool = false) -> Bool {
            guard !NeutrinoToken.stops.contains(token) else { return false }
            stats.generatedTokens += 1
            guide.observe(token)
            emit(token, isHidden)
            last = token
            return stats.generatedTokens < options.maxTokens
        }

        guard accept(last) else { return stats }
        while cached.count < contextLength, !isCancelled() {
            if options.drafting, hasDraft, !guide.isForcing, !guide.bansThinking {
                let limit = draftLimit(left: options.maxTokens - stats.generatedTokens, guide: guide)
                if limit > 0,
                    let draft = try propose(anchor: last, limit: limit, sampling: sampling, pace: &pace, stats: &stats)
                {
                    let argmax = try library.verify(
                        draft.tokens, parents: draft.isChain ? nil : draft.parents, logits: sampled)
                    let (emitted, path) = sampled
                        ? draft.acceptSampled(logits: library.logits, sampling: sampling)
                        : draft.acceptGreedy(argmax: argmax)
                    learn(from: draft, emitted: emitted, path: path, pace: &pace)
                    stats.passes += 1
                    stats.draftPasses += 1
                    stats.acceptedDrafts += path.count - 1
                    stats.verifyMS += library.lastVerifyMS

                    // Tokens past the end of the reply stay out of the cache.
                    let end = emitted.firstIndex { NeutrinoToken.stops.contains($0) }.map { $0 + 1 } ?? emitted.count
                    try library.commit(Array(path.prefix(end)))
                    let kept = path.prefix(end).map { draft.tokens[$0] }
                    cached += kept
                    context.extend(kept[...])
                    var goesOn = true
                    for token in emitted where goesOn { goesOn = accept(token) }
                    if goesOn { continue }
                    return stats
                }
            }
            let bansThinking = guide.bansThinking && !guide.isForcing
            let argmax = try library.step(last, logits: sampled || bansThinking)
            cached.append(last)
            context.extend([last])
            stats.passes += 1
            scheduler.observe(count: 1, length: cached.count, ms: library.lastStepMS, draftMS: pace.takeDraftMS(), experts: 8)
            stats.verifyMS += library.lastStepMS
            let margin = library.lastMargin
            if let forced = guide.takeForced() {
                guard accept(forced.token, isHidden: forced.isHidden) else { return stats }
                continue
            }
            let next = pick(argmax, sampling, bansThinking: bansThinking)
            if bansThinking { guide.banApplied() }
            pace.observe(margin: margin, token: next)
            guard accept(next) else { return stats }
        }
        return stats
    }

    /// Longest draft that may be verified in one pass here.
    private func draftLimit(left: Int, guide: ThinkingGuide) -> Int {
        let position = cached.count
        // The compressed cache seals a block every 64 tokens of the sliding layers and, four
        // tokens in, every 128 of the global ones. A pass must not cross either edge.
        let sliding = 64 - position % 64
        let global = position >= 4 ? 128 - (position - 4) % 128 : 132 - position
        var limit = min(library.draftWidth, left - 1, contextLength - position - 1, sliding - 1, global - 1)
        if let rest = guide.untilCut { limit = rest == 0 ? 0 : min(limit, rest) }
        return limit
    }

    /// The draft worth verifying now, or nil to take a plain step.
    private func propose(
        anchor: Int32, limit: Int, sampling: Sampling, pace: inout DraftPace, stats: inout NeutrinoStats
    ) throws -> Draft? {
        let match = context.match(last: anchor, limit: limit)
        let strong = match.length >= 8 && match.unanimous && context.agreement >= 0.999
            && (match.confidence.first ?? 0) >= 0.85
        let replaces = strong && match.tokens.count >= 4
        var draft: Draft?
        if !replaces, pace.shouldDraft(generated: stats.generatedTokens, hasContext: strong && match.tokens.count >= 2) {
            let attempt: DraftAttempt
            (draft, attempt) = usesRareTokens
                ? try draftChain(anchor: anchor, limit: limit, sampling: sampling)
                : try library.draftTree(
                    anchor: anchor, depth: pace.isProbing ? min(limit, 2) : limit, width: limit,
                    branch: sampling.temperature > 0 && !pace.isProbing && limit >= 3, sampling: sampling,
                    cost: scheduler.cost(width: library.draftWidth + 1, length: cached.count))
            pace.drafted(attempt, isEmpty: draft == nil)
            stats.headPasses += 1
            stats.draftMS += attempt.stepMS
        } else if !strong {
            return nil
        }
        if strong || replaces, let other = scheduler.contextDraft(match, anchor: anchor, length: cached.count),
            other.expectedSpeed > (draft?.expectedSpeed ?? 0) * 1.05
        {
            return other
        }
        return draft
    }

    /// Whether the text is rich in tokens outside the draft head's short vocabulary, as
    /// Cyrillic is. The head then has to score the full one. Fermion switches at 45%, which
    /// Russian prose often misses; at 15% it takes about a tenth fewer passes.
    private var usesRareTokens: Bool {
        let recent = cached.suffix(32)
        return recent.reduce(0) { $0 + (library.isCommon($1) ? 0 : 1) } * 100 > recent.count * 15
    }

    private func draftChain(
        anchor: Int32, limit: Int, sampling: Sampling
    ) throws -> (Draft?, DraftAttempt) {
        let first = try library.draftBegin(anchor: anchor, sampling: sampling)
        var draft = Draft(source: .head, tokens: [anchor, first.token])
        draft.confidence = [first.confidence]
        draft.proposals = [first.proposal]
        var survival = [scheduler.head.probability(first.confidence, depth: 0)]
        var spent = first.ms
        var ancestors: UInt32 = 1
        var parent: UInt32 = 0
        var steps = 1
        func best(_ survival: [Double], _ ms: Double) -> (count: Int, speed: Double) {
            scheduler.bestLength(
                survival: survival, draftMS: ms, length: cached.count, single: DraftScheduler.minGainSingle)
        }
        if survival[0] >= 0.45 {
            let plain = 1000 / scheduler.verifyMS(1, length: cached.count)
            while survival.count < limit, let chance = survival.last, chance >= 0.22 {
                // Worth another step of the head only if the longer draft should win.
                let step = scheduler.draftStepMS
                var longer = survival + [chance * 0.9]
                var ms = spent + step
                if survival.count + 1 < limit, chance >= 0.55 {
                    longer.append(chance * 0.8)
                    ms += step
                }
                guard best(longer, ms).speed > max(best(survival, spent).speed, plain * 1.03) * 1.002 else { break }
                let depth = survival.count
                let next = try library.draftNext(
                    depth: depth, token: draft.tokens[depth], parent: parent, ancestors: ancestors, sampling: sampling)
                parent = next.state
                ancestors |= 1 << next.state
                spent += next.ms
                steps += 1
                draft.tokens.append(next.token)
                draft.confidence.append(next.confidence)
                draft.proposals.append(next.proposal)
                survival.append(chance * scheduler.head.probability(next.confidence, depth: depth))
            }
        }
        let attempt = DraftAttempt(stepMS: spent / Double(steps), firstConfidence: first.confidence)
        let chosen = best(survival, spent)
        guard chosen.count > 0 else { return (nil, attempt) }
        draft.tokens = Array(draft.tokens.prefix(chosen.count + 1))
        draft.confidence = (0 ... chosen.count).map { $0 < draft.confidence.count ? draft.confidence[$0] : nil }
        draft.depths = Array(0 ... chosen.count)
        draft.topChild = (0 ... chosen.count).map { $0 < chosen.count ? $0 + 1 : -1 }
        draft.expectedSpeed = chosen.speed
        return (draft, attempt)
    }

    private func learn(from draft: Draft, emitted: [Int32], path: [Int], pace: inout DraftPace) {
        let accepted = path.count - 1
        let margins = library.lastMargins(draft.tokens.count)
        for (node, token) in zip(path, emitted) { pace.observe(margin: margins[node], token: token) }
        pace.verified(draft.source, accepted: accepted)
        scheduler.observe(
            count: draft.tokens.count, length: cached.count, ms: library.lastVerifyMS,
            draftMS: draft.source == .head ? pace.takeDraftMS() : nil, experts: library.lastVerifyExperts)
        switch draft.source {
        case .head:
            for (index, node) in path.enumerated() where draft.topChild[node] >= 0 {
                guard let raw = draft.confidence[node] else { continue }
                let hit = index + 1 < path.count && path[index + 1] == draft.topChild[node]
                scheduler.head.learn(raw, depth: draft.depths[node], hit: hit)
            }
        case .context:
            context.observe(accepted: accepted)
            for (depth, raw) in draft.confidence.prefix(accepted + 1).enumerated() {
                if let raw { scheduler.context.learn(raw, depth: depth, hit: depth < accepted) }
            }
        }
    }
}

/// Decides when to leave the draft head out for a few tokens: in open prose it misses often,
/// and a miss costs a head pass for nothing.
struct DraftPace {
    private var margin: Double
    private var sureStreak = 0
    private var skip = 0
    private var skipsLeft = 0
    private var misses = 0
    private var deferred = 0
    private var wins = 0.70
    private var draftMS: Double?

    init(margin: Double) {
        self.margin = min(margin, 8)
        sureStreak = margin >= 5 ? 1 : 0
    }

    var isProbing: Bool { skip >= 4 }

    /// How clearly the model preferred its token tells how easy the text is to predict.
    mutating func observe(margin new: Double, token: Int32) {
        guard token < NeutrinoToken.firstControl else { return }
        margin = 0.75 * margin + 0.25 * min(new, 8)
        sureStreak = new >= 5 ? sureStreak + 1 : 0
    }

    mutating func takeDraftMS() -> Double? {
        defer { draftMS = nil }
        return draftMS
    }

    mutating func shouldDraft(generated: Int, hasContext: Bool) -> Bool {
        if skip == 0, generated >= 8, margin < 2.2, sureStreak == 0, misses >= 1 {
            skip = 3
            skipsLeft = 3
            deferred = 0
        }
        let isProse = margin < 3 && (misses >= 3 || wins < 0.32)
        let isEasyAgain = (sureStreak >= 2 && margin >= 3.2) || margin >= 3.6
        let waits = skip >= 2 && margin < (isProse ? 2.8 : 2.2) && sureStreak == 0
            && deferred < (isProse ? 2 * skip : skip)
        if hasContext, skipsLeft > 0 || waits { return false }
        if skipsLeft > 0, !isEasyAgain {
            skipsLeft -= 1
            return false
        }
        if skipsLeft == 0, waits {
            deferred += 1
            return false
        }
        skipsLeft = 0
        deferred = 0
        return true
    }

    mutating func drafted(_ attempt: DraftAttempt, isEmpty: Bool) {
        draftMS = attempt.stepMS
        guard isEmpty else { return }
        missed(isUnsure: attempt.firstConfidence < 0.45)
    }

    private mutating func missed(isUnsure: Bool) {
        wins *= 0.8
        misses += 1
        guard (misses >= 2 && margin < 2.6) || (isUnsure && margin < 2.4) || (wins < 0.30 && margin < 2.6) else { return }
        skip = skip == 0 ? 2 : min(4, skip * 2)
        skipsLeft = skip
        deferred = 0
    }

    mutating func verified(_ source: Draft.Source, accepted: Int) {
        switch (source, accepted) {
        case (.head, 0): missed(isUnsure: false)
        case (.head, 1):
            wins = 0.78 * wins + 0.22 * 0.68
            clear()
        case (.head, _):
            wins = max(0.68, 0.78 * wins + 0.22)
            clear()
        case (.context, 2...), (.context, 1) where accepted >= 2 || margin >= 3:
            wins = max(wins, 0.65)
            clear()
        case (.context, 0) where skip > 0: skipsLeft = skip
        case (.context, _): break
        }
    }

    private mutating func clear() {
        misses = 0
        skip = 0
        skipsLeft = 0
        deferred = 0
    }
}

/// Read tool lists and system messages on disk, so that a client's first request after a
/// launch does not read thousands of tokens again.
private struct PrefixFiles {
    private static let kept = 4
    let directory: URL
    /// Ties a file to the weights it was computed with.
    let weights: String

    init(directory: URL, weights: URL) {
        self.directory = directory
        let size = (try? weights.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0
        self.weights = "\(weights.lastPathComponent) \(size)"
    }

    private func key(_ tokens: some Sequence<Int32>) -> [UInt8] {
        var hash = SHA256()
        hash.update(data: Data(weights.utf8))
        Array(tokens).withUnsafeBytes { hash.update(bufferPointer: $0) }
        return Array(hash.finalize())
    }

    private func file(_ key: [UInt8]) -> URL {
        directory.appending(path: key.prefix(16).map { String(format: "%02x", $0) }.joined() + ".prefix")
    }

    func load(_ tokens: ArraySlice<Int32>, into slot: Int, library: NeutrinoLibrary) -> [Int32]? {
        let key = key(tokens)
        let file = file(key)
        guard FileManager.default.fileExists(atPath: file.path),
            library.read(slot: slot, from: file, key: key) == Array(tokens)
        else { return nil }
        try? FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: file.path)
        return Array(tokens)
    }

    func store(_ tokens: [Int32], from slot: Int, library: NeutrinoLibrary) {
        let manager = FileManager.default
        try? manager.createDirectory(
            at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        let key = key(tokens)
        let file = file(key)
        if !library.write(slot: slot, to: file, key: key, tokens: tokens) { try? manager.removeItem(at: file) }
        let files = (try? manager.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.contentModificationDateKey])) ?? []
        func date(_ file: URL) -> Date {
            (try? file.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate ?? .distantPast
        }
        for old in files.filter({ $0.pathExtension == "prefix" }).sorted(by: { date($0) > date($1) }).dropFirst(Self.kept) {
            try? manager.removeItem(at: old)
        }
    }
}
