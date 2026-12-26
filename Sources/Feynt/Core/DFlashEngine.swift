import DFlashKit
import Foundation
import HuggingFace
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXVLM
import MLXNN
import Tokenizers

/// In-process engine with DFlash 2 speculation.
///
/// The drafter proposes a whole block per forward and the target verifies it in a single
/// pass, which lands around 4.7 accepted tokens per round on Qwen3.8-27B where the MTP path
/// this replaced managed roughly half that.
///
/// The target is loaded once and shared with an ``MLXEngine`` instance: that engine serves
/// every request the greedy DFlash loop cannot (see ``generate(turns:options:)``) without a
/// second copy of 16 GB of weights becoming resident.
actor DFlashEngine: InferenceEngine {
    private let fallback: MLXEngine
    private var context: ModelContext?
    private var generator: DFlashSpeculativeGenerator?
    /// The same checkpoint loaded as a vision model, sharing the text model's arrays, for
    /// the requests that carry an image. `nil` when the checkpoint has no vision tower.
    /// Speculation is a text-model path, so an image request decodes plainly.
    private var vision: MLXEngine?
    /// Where the vision half is loaded from, on the first request that carries an image:
    /// it costs 0.9 s and 0.89 GB on Qwen4, and most sessions never send one. Nil once
    /// tried, so a tower that failed to load is not retried on every image.
    private var visionDirectory: URL?
    /// Held from load to unload so mlx keeps the weights wired; see `load`.
    private var wired: WiredMemoryTicket?
    /// EOS ids for the loaded target, resolved once at load time.
    private var stopTokens: Set<Int> = []

    /// Recent prompts kept resident so a conversation is prefilled once rather than once
    /// per turn. Memory spent deliberately: every turn re-sends the whole history, and
    /// re-reading the weights for a prompt the model has already seen is the longest pause
    /// in the app. Four conversations, capped so they cannot crowd out the weights.
    private var prefixCache = PrefixCache(slots: 4, byteLimit: 12 << 30)

    /// Which kind of drafter `load` gets, and an optional LoRA to apply (from the spec).
    private let drafterKind: DrafterKind
    private let adapterDirectory: URL?
    /// The external-draft loop, when the drafter is a complete model rather than DFlash.
    private var external: ExternalDraftGenerator?
    /// Plain decoding over a prefix cache of its own, for the requests no drafter serves: a
    /// model without one, or a sampled request. Kept apart from the DFlash cache because its
    /// entries carry no drafter state.
    private var plain: CachedPlainGenerator?
    /// Tokens the external draft proposes per round: seven plus the pending token fill one
    /// eight-row tile of the small-M verify kernel.
    private static let externalDraftTokens = 7

    init(fallback: MLXEngine = MLXEngine(), drafterKind: DrafterKind = .dflash, adapterDirectory: URL? = nil) {
        self.fallback = fallback
        self.drafterKind = drafterKind
        self.adapterDirectory = adapterDirectory
    }

    var isLoaded: Bool { context != nil }
    /// A drafter can be present but unusable, so this reports whether the loop is really wired.
    var isSpeculative: Bool { generator != nil || external != nil || plain?.hasHead == true }

    // MARK: - Loading

    func load(modelDirectory: URL, drafterDirectory: URL?) async throws {
        guard ModelResolver.isInstalled(modelDirectory) else {
            throw EngineError.modelMissing(modelDirectory.path)
        }
        await unload()

        var loaded: ModelContext
        do {
            // The text factory by name: with MLXVLM linked the generic loader picks the
        // vision model for a multimodal checkpoint, and DFlash taps the text model.
        loaded = try await LLMModelFactory.shared.load(from: modelDirectory, using: CompatTokenizerLoader())
        } catch {
            throw EngineError.loadFailed(error.localizedDescription)
        }
        // Same reason as in ``MLXEngine``: a directory load leaves the tool-call format
        // unset, and the fallback engine adopts this very context.
        loaded.configuration.toolCallFormat = ToolBridge.format(
            for: loaded, directory: modelDirectory)
        AppLog.write("loaded target \(modelDirectory.lastPathComponent)"
            + ", tool calls: \(loaded.configuration.toolCallFormat?.rawValue ?? "none")")

        context = loaded
        stopTokens = Self.stopTokens(for: loaded)
        await fallback.adopt(context: loaded)
        // A snapshot is only valid for the model it was taken from.
        prefixCache = PrefixCache(slots: 4, byteLimit: 12 << 30)
        var head: (any MTPDrafterModel)?
        var headTokens = [Int]()
        switch drafterKind {
        case .dflash:
            generator = Self.makeGenerator(
                context: loaded, drafterDirectory: drafterDirectory, prefixCache: prefixCache)
        case .external:
            external = Self.makeExternal(context: loaded, drafterDirectory: drafterDirectory)
        case .mtpHead:
            head = await loadHead(directory: drafterDirectory)
            if head != nil {
                headTokens = Self.cyrillicTokens(loaded.tokenizer)
                AppLog.write("the MTP head drafts over \(headTokens.count) Cyrillic tokens besides the commonest")
            }
        }
        // Eight slots, not the DFlash loop's four: a request leaves up to three entries, and an
        // agent and a chat at once should not evict each other's.
        plain = CachedPlainGenerator(
            model: loaded.model, prefixCache: PrefixCache(slots: 8, byteLimit: 12 << 30),
            drafter: head, draftExtraTokens: headTokens,
            disk: Self.snapshotStore(
                model: modelDirectory, drafter: head == nil ? nil : drafterDirectory, adapter: adapterDirectory))
        // After the drafter: both loops swap the target's layers for the small-M kernel,
        // and a swap after the adapter would replace the adapted layers and drop it.
        // Qwen4 takes it inside the model, before the Metal decoder is built on the first
        // generation, which then decodes with it.
        if let adapterDirectory {
            do {
                let count: Int
                if let qwen4 = loaded.model as? Qwen4ExpModel {
                    count = try LoRAAdapter.apply(directory: adapterDirectory, to: qwen4)
                } else if let target = Self.textModel(loaded) {
                    count = try LoRAAdapter.apply(
                        directory: adapterDirectory, to: target, renaming: (from: "model.language_model.", to: "model."))
                } else {
                    throw LoRAAdapter.Failure.unsupported("the model is neither Qwen3.5-family nor Qwen4")
                }
                AppLog.write("applied adapter \(adapterDirectory.lastPathComponent) to \(count) layers")
            } catch {
                // A model sold as adapted must not quietly answer as the base model.
                throw EngineError.loadFailed("adapter \(adapterDirectory.lastPathComponent): \(error.localizedDescription)")
            }
        }
        visionDirectory = modelDirectory
        // Without a wired limit macOS stops keeping the weights resident once the GPU has
        // been idle for about a second, and the next request waits for them: a follow-up
        // that prefills in 100 ms took 610-850 ms after any pause of a second or more,
        // which is every request after a tool that ran that long or a user who read the
        // answer. Half of that is mlx's side, fixed here; the other half is the Metal
        // decoder's own buffers, which it keeps resident itself. Held while the model is
        // loaded rather than per request: the pause between requests is the case.
        // `FEYNT_WIRED=0` leaves it off, for measuring against.
        if ProcessInfo.processInfo.environment["FEYNT_WIRED"] != "0" {
            // The weights plus room for the caches; what does not fit is simply not wired.
            let ticket = WiredMemoryTicket(
                size: MLX.Memory.activeMemory + (4 << 30), policy: MLX.WiredSumPolicy())
            let limit = await ticket.start()
            wired = ticket
            AppLog.write(String(format: "wired limit %.1f GB", Double(limit) / 1e9))
        }
        plain?.prepare()
    }

    /// The prompts kept on disk for this model, nil when the setting is off or the folder
    /// cannot be made: the engine works the same without them.
    private static func snapshotStore(model: URL, drafter: URL?, adapter: URL?) -> SnapshotStore? {
        guard AppSettings.keepsPromptsOnDisk else { return nil }
        let label = [model.lastPathComponent, adapter?.lastPathComponent].compactMap { $0 }.joined(separator: "+")
        do {
            return try SnapshotStore(
                label: label, key: SnapshotStore.key(directories: [model, drafter, adapter]))
        } catch {
            AppLog.write("prompt cache: no folder on disk: \(error.localizedDescription)")
            return nil
        }
    }

    /// The vision half of a multimodal checkpoint, built over the resident text model. A
    /// failure costs images, never text: it is logged and the model serves text as before.
    private static func loadVision(directory: URL, text: ModelContext) async -> MLXEngine? {
        guard let data = try? Data(contentsOf: directory.appending(component: "config.json")),
            let config = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            config["vision_config"] != nil
        else { return nil }
        guard let module = text.model as? Module else { return nil }
        let before = MLX.Memory.activeMemory
        let started = Date()
        do {
            let context = try await VLMModelFactory.shared.loadSharingLanguageModel(
                directory: directory, languageModel: module, tokenizer: text.tokenizer,
                configuration: text.configuration)
            let engine = MLXEngine()
            await engine.adopt(context: context)
            AppLog.write(String(
                format: "loaded vision for %@ in %.1fs, +%.2f GB",
                directory.lastPathComponent, Date().timeIntervalSince(started),
                Double(MLX.Memory.activeMemory - before) / 1e9))
            return engine
        } catch {
            AppLog.write("vision not loaded for \(directory.lastPathComponent): \(error.localizedDescription)")
            return nil
        }
    }

    /// How many tokens a round may draft. `nil` - the default - lets the generator grow
    /// the width itself and lets its own gate decide whether to draft at all.
    ///
    /// The width that pays depends on how long the context is, and no single number wins.
    /// Measured on Ornith, alternating order, four runs each:
    ///
    ///                      3.2k of context        29-token prompt
    ///     pinned to 7      78-84 tok/s  3.54      136-178 tok/s   6.26 accepted per round
    ///     grown by itself  62-72        3.00      218-262        11.55
    ///     pinned to 15     48-61        2.64
    ///
    /// One tile of the small-M kernel is eight rows, so a block wider than seven pays for
    /// a second read of the weights per round. Over 3.2k tokens of context that second
    /// read costs more than the extra drafts return, and narrowing the block is worth
    /// about 20%. On a short prompt the same narrowing throws away half the acceptance
    /// and costs about 35%. So the decision belongs to the context length, which neither
    /// this cap nor the generator's gate - it watches acceptance only - currently reads.
    /// Until that lands upstream the product keeps the generator's own behaviour.
    ///
    /// `FEYNT_DRAFT_CAP` pins a width for measuring. It exists because the obvious way to
    /// get a plain baseline - remove the drafter - swaps this loop for the library's and
    /// compares two implementations rather than two widths.
    private static var draftCap: Int? {
        ProcessInfo.processInfo.environment["FEYNT_DRAFT_CAP"].flatMap(Int.init)
    }

    /// Spends a round's verified rows on a tree of candidates instead of one chain.
    /// Off in the library and off here; `FEYNT_TREE=1` turns it on for a measuring run.
    /// It is a knob rather than a setting for the same reason the cap above is: the shape
    /// that pays depends on the workload, and nothing has measured which way that goes on
    /// this model yet.
    private static var treeSpeculation: Bool {
        ProcessInfo.processInfo.environment["FEYNT_TREE"] == "1"
    }

    /// Quantises the drafter's linear layers after loading. A measuring knob, like the two
    /// above, and the one that decides an open question: on an A3B MoE the target reads
    /// only ~2 GB of its 4-bit weights per token, so a bf16 drafter of 0.8-1.0 GB is
    /// roughly half of what it is drafting for. On the dense 27B the same drafter is a
    /// quarter. If that ratio is what sinks the better drafter here, four bits should
    /// show it: the selector is left alone either way, the loader only takes linears.
    /// Quantises the drafter's linear layers after loading; the selector is left alone.
    /// A measuring knob only — no catalog entry carries a quantisation, because measuring
    /// one found a 6% win on one agent prompt and a 5% loss on another. What it did settle
    /// is that the round is not bound by the drafter's bytes: cutting seven eighths of
    /// them moved 4-5%.
    private static var drafterBits: Int? {
        guard let bits = ProcessInfo.processInfo.environment["FEYNT_DRAFTER_BITS"]
            .flatMap(Int.init), bits > 0
        else { return nil }
        return bits
    }

    /// Never fatal. Speculation is a speed feature, so an unsupported target or a broken
    /// drafter costs tokens per second and nothing else — the model still answers.
    private static func makeGenerator(
        context: ModelContext, drafterDirectory: URL?, prefixCache: PrefixCache
    ) -> DFlashSpeculativeGenerator? {
        guard let drafterDirectory else {
            AppLog.write("drafter skipped: none configured; speculation off")
            return nil
        }
        guard ModelResolver.isInstalled(drafterDirectory) else {
            AppLog.write("drafter skipped: no weights at \(drafterDirectory.path)")
            return nil
        }
        // MoE targets are Qwen35Model subclasses, so they resolve through `languageModel`
        // rather than a direct cast.
        guard
            let target = context.model as? Qwen35TextModel
                ?? (context.model as? Qwen35Model)?.languageModel
        else {
            AppLog.write("target \(type(of: context.model)) is not Qwen3.5-family; speculation off")
            return nil
        }
        do {
            let bits = Self.drafterBits
            // MLX reports a bad tensor shape or an impossible quantisation by calling its
            // error handler, and the default handler ends the process - which is how a
            // measuring knob set to zero bits turned into a SIGTRAP in the released app
            // on 2026-10-04. `withError` turns that into a Swift error, which the `catch`
            // below already knows how to answer: speculation off, the model still replies.
            // Not wrapped in `withError`, and that was tried: MLX raises an impossible
            // quantisation from its own thread, where a scoped handler is not installed,
            // so the process still ended on SIGTRAP (exit 133) with the load and a forced
            // `eval` both inside the scope. Catching this class needs a handler installed
            // globally at launch, not a scope here. Until then a bad drafter can still end
            // the app - which is what the released 0.7.0 did on 2026-10-04.
            let drafter = try DFlashDraftModel.load(
                directory: drafterDirectory, quantizeBits: bits)
            let generator = DFlashSpeculativeGenerator(
                target: target, drafter: drafter, maximumDraftTokens: Self.draftCap,
                prefixCache: prefixCache, treeSpeculation: Self.treeSpeculation)
            // The round's shape decides how many target forwards a reply costs, so it
            // belongs in the log next to the block width rather than being inferred
            // from the tokens per second afterwards.
            AppLog.write(
                "loaded drafter \(drafterDirectory.lastPathComponent), "
                    + "block \(drafter.configuration.blockSize), "
                    + "cap \(generator.cap)\(generator.adaptiveWidth ? " adaptive" : " pinned"), "
                    + (bits.map { "drafter \($0)-bit, " } ?? "")
                    + "round \(generator.treeSpeculation ? "tree" : "chain")")
            return generator
        } catch {
            AppLog.write("drafter unusable (\(error.localizedDescription)); speculation off")
            return nil
        }
    }

    private static func textModel(_ context: ModelContext) -> Qwen35TextModel? {
        context.model as? Qwen35TextModel ?? (context.model as? Qwen35Model)?.languageModel
    }

    /// Never fatal, like ``makeGenerator``: without its draft the model still answers.
    /// The model's MTP head, for the rounds of ``CachedPlainGenerator``. Never fatal: without
    /// it the rounds run on the prompt's guesses alone.
    private func loadHead(directory: URL?) async -> (any MTPDrafterModel)? {
        guard let directory else { return nil }
        guard ModelResolver.isInstalled(directory) else {
            AppLog.write("MTP head skipped: no weights at \(directory.path)")
            return nil
        }
        do {
            let started = Date()
            // The head has no tokenizer of its own, and the factory asks for none.
            let head = try await MTPDrafterModelFactory.shared.load(
                from: directory, using: CompatTokenizerLoader())
            AppLog.write(String(
                format: "loaded MTP head %@ in %.1fs", directory.lastPathComponent,
                Date().timeIntervalSince(started)))
            return head.model
        } catch {
            AppLog.write("MTP head unsupported (\(error.localizedDescription)); rounds without its drafts")
            return nil
        }
    }

    /// The tokens with a Cyrillic letter. The head drafts over the 65,536 lowest ids, which
    /// hold the commonest tokens of English and of code and almost none of Russian: of
    /// Qwen4's 18,580 tokens with a Cyrillic letter 18,229 lie above them, and a token the
    /// head has no row for is a draft it cannot make. Each row more is one more to multiply
    /// a draft, so this is the script the app's user writes in, not every script.
    private static func cyrillicTokens(_ tokenizer: any MLXLMCommon.Tokenizer) -> [Int] {
        var tokens = [Int]()
        var id = 0
        while let token = tokenizer.convertIdToToken(id) {
            if spellsCyrillic(token) { tokens.append(id) }
            id += 1
        }
        return tokens
    }

    /// Whether a vocabulary entry holds a letter of U+0400 to U+052F. A byte-level vocabulary
    /// names a token by its UTF-8 bytes, one scalar a byte (a printable Latin-1 byte is itself,
    /// 0x80 to 0xA0 are U+0122 to U+0142 and 0xAD is U+0143), so there a letter is a lead byte
    /// 0xD0 to 0xD4 and its continuation; a vocabulary of plain text names it by the letter.
    static func spellsCyrillic(_ token: String) -> Bool {
        var lead: UInt32?
        for scalar in token.unicodeScalars {
            let value = scalar.value
            if (0x400 ... 0x52F).contains(value) { return true }
            if let lead {
                let byte: UInt32? = switch value {
                case 0xA1 ... 0xAC, 0xAE ... 0xBF: value
                case 0x122 ... 0x142: value - 0x122 + 0x80
                case 0x143: 0xAD
                default: nil
                }
                if let byte, lead < 0xD4 || byte <= 0xAF { return true }
            }
            lead = (0xD0 ... 0xD4).contains(value) ? value : nil
        }
        return false
    }

    private static func makeExternal(context: ModelContext, drafterDirectory: URL?) -> ExternalDraftGenerator? {
        guard let drafterDirectory, ModelResolver.isInstalled(drafterDirectory) else {
            AppLog.write("external draft skipped: none on disk; speculation off")
            return nil
        }
        guard let target = textModel(context) else {
            AppLog.write("target \(type(of: context.model)) is not Qwen3.5-family; speculation off")
            return nil
        }
        do {
            let started = Date()
            let draft = try ExternalDraftGenerator.loadDraft(directory: drafterDirectory)
            let swapped = enableSmallMQuantizedMatmul(in: target)
            AppLog.write(String(
                format: "loaded external draft %@ (4-bit) in %.1fs, %d drafts a round, small-M on %d layers",
                drafterDirectory.lastPathComponent, Date().timeIntervalSince(started), externalDraftTokens, swapped))
            return ExternalDraftGenerator(target: target, draft: draft, draftTokens: externalDraftTokens)
        } catch {
            AppLog.write("external draft unusable (\(error.localizedDescription)); speculation off")
            return nil
        }
    }

    /// Every source the MLX loop consults, so a stop the fallback honours is honoured here too.
    private static func stopTokens(for context: ModelContext) -> Set<Int> {
        var ids = context.configuration.eosTokenIds
        if let eos = context.tokenizer.eosTokenId { ids.insert(eos) }
        for token in context.configuration.extraEOSTokens {
            if let id = context.tokenizer.convertTokenToId(token) { ids.insert(id) }
        }
        return ids
    }

    // MARK: - Unloading

    func unload() async {
        guard context != nil || generator != nil || external != nil || plain != nil else {
            return
        }
        context = nil
        generator = nil
        external = nil
        let retiringPlain = plain
        plain = nil
        await retiringPlain?.shutdown()
        stopTokens = []
        visionDirectory = nil
        if let wired {
            _ = await wired.end()
            self.wired = nil
        }
        if let vision {
            await vision.unload()
            self.vision = nil
        }
        // The snapshots hold GPU buffers of their own; leaving them behind would defeat the
        // point of unloading.
        prefixCache.clear()
        // The fallback holds the same context; both references have to go before the buffers do.
        await fallback.unload()
        MLX.Memory.clearCache()
        AppLog.write("unloaded model, GPU cache cleared")
    }

    // MARK: - Generation

    func generate(
        turns: [EngineTurn], options: GenerationOptions
    ) async throws -> AsyncStream<EngineEvent> {
        guard let context else { throw EngineError.notLoaded }
        if turns.contains(where: { !$0.images.isEmpty }) {
            if vision == nil, let directory = visionDirectory {
                visionDirectory = nil
                vision = await Self.loadVision(directory: directory, text: context)
            }
            guard let vision else { throw EngineError.noVision }
            return try await vision.generate(turns: turns, options: options)
        }

        // The DFlash loop accepts a draft when it matches the target's argmax; speculative
        // sampling is not implemented yet, so a sampled request decodes plainly, where the
        // requested temperature is honoured. A schema mask needs every step's logits, which
        // only the MLX path hands to a processor.
        let speculative = (generator != nil || external != nil) && options.temperature <= 0
        guard options.responseFormat == nil, speculative || plain != nil else {
            return try await fallback.generate(turns: turns, options: options)
        }

        let messages = ToolBridge.messages(from: turns)
        // Qwen's chat template reads `enable_thinking`; off by default because with thinking
        // on the model can spend the whole budget reasoning and return an empty answer.
        let userInput = UserInput(
            chat: messages, tools: options.tools,
            additionalContext: options.thinkingContext(options.thinking))
        let input = try await context.processor.prepare(input: userInput)
        let prompt = input.text.tokens.asArray(Int.self)
        try options.checkContext(promptTokens: prompt.count)

        let stops = stopTokens
        let tokenizer = context.tokenizer
        // The loop yields raw token ids, so the tool-call syntax arrives here as ordinary
        // text and has to be pulled back out - the same processor the MLX path gets from the
        // library, in the dialect resolved at load time. Without it a request carrying tools
        // fell through to plain decoding, which cost this path the prefix cache on exactly
        // the requests an agent makes: the same 3187-token conversation re-sent took 2.96s
        // every single time, against 5.26s cold and 1.00s warm now.
        //
        // The trade is real and worth naming. Speculation on a tool-carrying request lands
        // around 1.6 accepted per round on prose, where a block of 16 does not pay for
        // itself: sustained decode falls from 64-68 to 47-49 tok/s. Prefill dominates an
        // agent's turn - a call is thirty tokens against three thousand of context - so
        // skipping it wins up to roughly 500 generated tokens, and past that the two paths
        // draw level. If a workload ever lives out there, the gate belongs on measured
        // acceptance rather than on the presence of tools.
        let toolFormat = context.configuration.toolCallFormat ?? .json
        let tools = options.tools
        let boundaries = Self.messageBoundaries(in: prompt, tokenizer: tokenizer)
        let raw = decode(
            prompt: prompt, root: boundaries.root, checkpoints: boundaries.last.map { [$0] } ?? [],
            options: options, speculative: speculative, stopTokens: stops)

        let promptTail = tokenizer.decode(tokenIds: Array(prompt.suffix(8)))
        return AsyncStream<EngineEvent> { continuation in
            let task = Task {
                // Incremental decode: re-decoding the whole array per token is quadratic, and
                // a token is often half a UTF-8 character, which a per-token `decode` mangles.
                var detokenizer = NaiveStreamingDetokenizer(tokenizer: tokenizer)
                var router = ReplyRouter(
                    promptTail: promptTail, format: toolFormat, tools: tools, log: { AppLog.write($0) })

                for await event in raw {
                    switch event {
                    case .token(let id):
                        // The loop emits the stop token itself; it is a control marker, not text.
                        guard !stops.contains(id) else { continue }
                        detokenizer.append(token: id)
                        if let chunk = detokenizer.next() {
                            for item in router.consume(chunk) { continuation.yield(item) }
                        }
                    case .finished(let statistics):
                        for item in router.finish() { continuation.yield(item) }
                        continuation.yield(.finished(statistics))
                    case .failed(let reason):
                        AppLog.write("dflash generation failed: \(reason)")
                        for item in router.finish() { continuation.yield(item) }
                        continuation.yield(.text("\n[generation failed: \(reason)]"))
                        continuation.yield(.finished(GenerationStats()))
                    }
                }
                for item in router.finish() { continuation.yield(item) }
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// Token ids from whichever loop this model drafts with, and one closing event.
    private enum DecodeEvent: Sendable {
        case token(Int)
        case finished(GenerationStats)
        case failed(String)
    }

    /// Where the plain loop snapshots besides the end of the prompt, as ChatML marks messages:
    /// `root` where the first message that is not a system one starts, `last` where the newest
    /// one does. Both nil for a template without `<|im_start|>`.
    ///
    /// "Not a system one" rather than "the second": Qwen4's template renders the tools as a
    /// system block of their own ahead of the system prompt, and a root there kept 154 tokens
    /// of a 28k-token prefix.
    private static func messageBoundaries(
        in prompt: [Int], tokenizer: any MLXLMCommon.Tokenizer
    ) -> (root: Int?, last: Int?) {
        guard let start = tokenizer.convertTokenToId("<|im_start|>") else { return (nil, nil) }
        let system = tokenizer.encode(text: "system", addSpecialTokens: false)
        // The last marker opens the assistant turn being generated.
        let starts = prompt.indices.filter { prompt[$0] == start }.dropLast()
        let root = starts.first { !prompt[($0 + 1)...].starts(with: system) }
        return (root.flatMap { $0 > 0 ? $0 : nil }, starts.last.flatMap { $0 > 0 ? $0 : nil })
    }

    private func decode(
        prompt: [Int], root: Int?, checkpoints: [Int], options: GenerationOptions, speculative: Bool,
        stopTokens: Set<Int>
    ) -> AsyncStream<DecodeEvent> {
        let maximumTokens = options.maxTokens
        let (stream, continuation) = AsyncStream<DecodeEvent>.makeStream()
        if speculative, let generator {
            let task = Task {
                for await event in generator.stream(
                    prompt: prompt, maximumTokens: maximumTokens, stopTokens: stopTokens)
                {
                    switch event {
                    case .token(let id): continuation.yield(.token(id))
                    case .finished(let statistics):
                        continuation.yield(.finished(Self.stats(from: statistics, promptTokens: prompt.count)))
                    case .failed(let reason): continuation.yield(.failed(reason))
                    }
                }
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        } else if speculative, let external {
            let cancelled = CancelSignal()
            // The loop blocks on the GPU between tokens, so it runs on a thread of its own.
            let thread = Thread {
                do {
                    let statistics = try external.generate(
                        prompt: prompt, maximumTokens: maximumTokens, stopTokens: stopTokens,
                        isCancelled: { cancelled.isSet }, onToken: { continuation.yield(.token($0)) })
                    continuation.yield(.finished(Self.stats(from: statistics, promptTokens: prompt.count)))
                } catch {
                    continuation.yield(.failed(error.localizedDescription))
                }
                continuation.finish()
            }
            thread.qualityOfService = .userInitiated
            continuation.onTermination = { _ in cancelled.set() }
            thread.start()
        } else if let plain {
            let cancelled = CancelSignal()
            let parameters = GenerateParameters(
                maxTokens: maximumTokens, temperature: options.temperature, topP: 0.8)
            // Same reason as the external loop: it blocks on the GPU between tokens.
            let thread = Thread {
                do {
                    let statistics = try plain.generate(
                        prompt: prompt, root: root, checkpoints: checkpoints, parameters: parameters,
                        stopTokens: stopTokens,
                        isCancelled: { cancelled.isSet }, onToken: { continuation.yield(.token($0)) })
                    let stats = Self.stats(from: statistics, promptTokens: prompt.count)
                    // Whether an agent's turns hit the cache is invisible from outside; this
                    // line is how a client that busts it gets noticed.
                    let metal = statistics.metal.map {
                        " on Metal, rounds \($0.kept)/\($0.pairs) kept, \($0.single) single"
                            + ($0.drafts > 0 ? ", the head's \($0.draftsKept)/\($0.drafts)" : "")
                    } ?? ""
                    AppLog.write(String(
                        format: "plain: prompt %d, cached %d (root %@, last %@), prefill %.1fs, %d tokens at %.1f tok/s%@",
                        prompt.count, statistics.reusedPromptTokens,
                        root.map(String.init) ?? "-", checkpoints.first.map(String.init) ?? "-",
                        statistics.prefillSeconds, statistics.tokens, stats.tokensPerSecond,
                        metal))
                    continuation.yield(.finished(stats))
                } catch {
                    continuation.yield(.failed(error.localizedDescription))
                }
                continuation.finish()
            }
            thread.qualityOfService = .userInitiated
            continuation.onTermination = { _ in cancelled.set() }
            thread.start()
        } else {
            continuation.finish()
        }
        return stream
    }

    private static func stats(
        from statistics: CachedPlainGenerator.Statistics, promptTokens: Int
    ) -> GenerationStats {
        var stats = GenerationStats()
        stats.generatedTokens = statistics.tokens
        stats.promptTokens = promptTokens
        stats.cachedPromptTokens = statistics.reusedPromptTokens
        // The first token arrives with the prefill, so the decode rate counts the rest.
        let decodeSeconds = statistics.seconds - statistics.prefillSeconds
        if decodeSeconds > 0, statistics.tokens > 1 {
            stats.tokensPerSecond = Double(statistics.tokens - 1) / decodeSeconds
        }
        if statistics.prefillSeconds > 0 {
            stats.promptTokensPerSecond =
                Double(promptTokens - statistics.reusedPromptTokens) / statistics.prefillSeconds
        }
        return stats
    }

    private static func stats(
        from statistics: ExternalDraftGenerator.Statistics, promptTokens: Int
    ) -> GenerationStats {
        var stats = GenerationStats()
        stats.generatedTokens = statistics.tokens
        stats.promptTokens = promptTokens
        let decodeSeconds = statistics.seconds - statistics.prefillSeconds
        if decodeSeconds > 0 { stats.tokensPerSecond = Double(statistics.tokens) / decodeSeconds }
        if statistics.prefillSeconds > 0 {
            stats.promptTokensPerSecond = Double(promptTokens) / statistics.prefillSeconds
        }
        stats.acceptedPerStep = statistics.meanAccepted
        stats.speculative = true
        stats.draftSeconds = statistics.draftSeconds
        stats.verifySeconds = statistics.verifySeconds
        stats.roundCount = statistics.rounds
        return stats
    }

    private static func stats(
        from statistics: DFlashGenerationStatistics, promptTokens: Int
    ) -> GenerationStats {
        var stats = GenerationStats()
        stats.generatedTokens = statistics.tokens
        stats.promptTokens = promptTokens
        // Prefill is excluded from tok/s so the number stays comparable with the MLX path's,
        // which reports prompt and decode rates separately for the same reason.
        let decodeSeconds = statistics.seconds - statistics.prefillSeconds
        if decodeSeconds > 0 {
            stats.tokensPerSecond = Double(statistics.tokens) / decodeSeconds
        }
        // Over the tokens that were prefilled, as the plain path counts it: the cached ones
        // took no time, and a client turns this rate back into the prefill's duration.
        if statistics.prefillSeconds > 0 {
            stats.promptTokensPerSecond =
                Double(promptTokens - statistics.reusedPromptTokens) / statistics.prefillSeconds
        }
        stats.acceptedPerStep = statistics.meanAcceptedPerRound
        stats.cachedPromptTokens = statistics.reusedPromptTokens
        stats.speculative = true
        stats.draftSeconds = statistics.draftSeconds
        stats.verifySeconds = statistics.verifySeconds
        stats.rollbackSeconds = statistics.rollbackSeconds
        stats.plainSeconds = statistics.plainSeconds
        stats.plainTokens = statistics.plainTokens
        stats.roundCount = statistics.roundCount
        return stats
    }
}

/// Set from any thread, read by a decode loop between tokens.
private final class CancelSignal: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    func set() { lock.lock(); value = true; lock.unlock() }
    var isSet: Bool { lock.lock(); defer { lock.unlock() }; return value }
}
