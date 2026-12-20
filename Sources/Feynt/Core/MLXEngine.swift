import Foundation
import HuggingFace
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers

/// In-process engine: MLX Swift runs the weights inside this app, so there is no server,
/// no port and no child process to supervise.
///
/// Speculative decoding uses the MTP drafter path that mlx-swift-lm ships for Qwen3.5-class
/// models. When no usable drafter is present the engine degrades to ordinary single-token
/// generation instead of refusing to run.
actor MLXEngine: InferenceEngine {
    private var context: ModelContext?
    private var drafter: (any MTPDrafterModel)?
    private var registeredDrafterTypes = false

    /// `blockSize - 1` tokens are drafted per round plus the bonus token from the previous
    /// verify; 4 is the value mlx-vlm's example configs use.
    private let draftBlockSize = 4

    var isLoaded: Bool { context != nil }
    var isSpeculative: Bool { drafter != nil }

    // MARK: - Loading

    func load(modelDirectory: URL, drafterDirectory: URL?) async throws {
        guard ModelResolver.isInstalled(modelDirectory) else {
            throw EngineError.modelMissing(modelDirectory.path)
        }
        await unload()

        let tokenizerLoader = CompatTokenizerLoader()
        do {
            // The text factory by name: with MLXVLM linked the generic loader picks the
        // vision model for a multimodal checkpoint, and DFlash taps the text model.
        var loaded = try await LLMModelFactory.shared.load(from: modelDirectory, using: tokenizerLoader)
            // The generation loop parses tool calls with whatever format this configuration
            // names, defaulting to `.json`. Loading from a directory leaves it nil — the
            // library only fills it for models named in its own registry — so an LFM2 model
            // would have every `<|tool_call_start|>` call read as plain text. Resolve it here.
            loaded.configuration.toolCallFormat = ToolBridge.format(
                for: loaded, directory: modelDirectory)
            context = loaded
        } catch {
            throw EngineError.loadFailed(error.localizedDescription)
        }
        AppLog.write("loaded target \(modelDirectory.lastPathComponent)"
            + ", tool calls: \(context?.configuration.toolCallFormat?.rawValue ?? "none")")

        if let drafterDirectory {
            drafter = await loadDrafter(directory: drafterDirectory, tokenizerLoader: tokenizerLoader)
        }
    }

    /// Take over a target somebody else already loaded.
    ///
    /// ``DFlashEngine`` hands its own context here so the requests its greedy loop cannot
    /// serve fall through to ordinary MLX generation without a second 16 GB copy of the
    /// weights becoming resident. No MTP drafter is attached: DFlash replaced that path, and
    /// the fallback exists to be correct, not fast.
    func adopt(context: ModelContext) {
        self.context = context
        drafter = nil
    }

    /// A drafter failure is never fatal: speculation is a speed optimisation, so we log the
    /// reason and continue without it.
    private func loadDrafter(
        directory: URL, tokenizerLoader: any TokenizerLoader
    ) async -> (any MTPDrafterModel)? {
        guard ModelResolver.isInstalled(directory) else {
            AppLog.write("drafter skipped: no weights at \(directory.path)")
            return nil
        }
        if !registeredDrafterTypes {
            await Qwen35TextMTPRegistration.register()
            registeredDrafterTypes = true
        }
        do {
            let drafterContext = try await MTPDrafterModelFactory.shared.load(
                from: directory, using: tokenizerLoader)
            AppLog.write("loaded drafter \(directory.lastPathComponent)")
            return drafterContext.model
        } catch {
            AppLog.write("drafter unsupported (\(error.localizedDescription)); speculation off")
            return nil
        }
    }

    // MARK: - Unloading

    /// Drop every reference and return the buffers to the OS. In-process we control this
    /// directly — no process exit needed.
    func unload() async {
        guard context != nil || drafter != nil else { return }
        context = nil
        drafter = nil
        MLX.Memory.clearCache()
        AppLog.write("unloaded model, GPU cache cleared")
    }

    // MARK: - Generation

    /// Vocabulary tables for the JSON mask, built once per model: classifying every token
    /// of a 248k vocabulary costs seconds, and a second request should not pay it again.
    private static let vocabularyCache = TokenVocabularyCache()

    /// Generation under a JSON schema, with mac-mlx's grammar mask as the logit processor.
    /// No speculation here: the mask has to see every step's logits, and the drafter's
    /// proposals would be verified against a distribution it never saw.
    private static func constrained(
        input: LMInput, parameters: GenerateParameters, context: ModelContext,
        format: ResponseFormat
    ) throws -> AsyncStream<Generation> {
        var stops = context.configuration.eosTokenIds
        if let eos = context.tokenizer.eosTokenId { stops.insert(eos) }
        for token in context.configuration.extraEOSTokens {
            if let id = context.tokenizer.convertTokenToId(token) { stops.insert(id) }
        }
        let processor = JSONConstraintProcessor(
            format: format, inner: parameters.processor(), cache: vocabularyCache,
            modelID: context.configuration.name, tokenizer: context.tokenizer,
            stopTokenIDs: stops, greedy: parameters.temperature == 0)
        let iterator = try TokenIterator(
            input: input, model: context.model, processor: processor,
            sampler: parameters.sampler(), prefill: parameters.prefill,
            maxTokens: parameters.maxTokens)
        return MLXLMCommon.generate(input: input, context: context, iterator: iterator)
    }

    func generate(
        turns: [EngineTurn], options: GenerationOptions
    ) async throws -> AsyncStream<EngineEvent> {
        guard let context else { throw EngineError.notLoaded }

        let messages = ToolBridge.messages(from: turns)
        // Qwen's chat template reads `enable_thinking`; off by default because with thinking
        // on the model can spend the whole budget reasoning and return an empty answer.
        // A schema-constrained answer has to start at the first generated token, so it never
        // reasons first: the mask would hold the model to JSON inside its own think block.
        let userInput = UserInput(
            chat: messages, tools: options.tools,
            additionalContext: options.thinkingContext(options.thinking && options.responseFormat == nil))
        let input = try await context.processor.prepare(input: userInput)
        try options.checkContext(promptTokens: input.text.tokens.size)
        let parameters = GenerateParameters(
            maxTokens: options.maxTokens, temperature: options.temperature, topP: 0.8)

        let raw: AsyncStream<Generation>
        if let format = options.responseFormat {
            raw = try Self.constrained(
                input: input, parameters: parameters, context: context, format: format)
        } else if let drafter {
            raw = try MLXLMCommon.generate(
                input: input, parameters: parameters, context: context,
                mtpDrafter: drafter, blockSize: draftBlockSize)
        } else {
            raw = try MLXLMCommon.generate(
                input: input, parameters: parameters, context: context)
        }

        let speculative = drafter != nil
        let promptTail = context.tokenizer.decode(tokenIds: Array(input.text.tokens.asArray(Int.self).suffix(8)))
        return AsyncStream<EngineEvent> { continuation in
            let task = Task {
                // A model with a reasoning configuration has its block routed by the library,
                // which sends the answer as plain chunks: primed here too, the splitter would
                // wait for a closing tag that never comes and call the whole answer reasoning.
                var splitter =
                    context.configuration.reasoningConfig == nil
                    ? ThinkingSplitter(promptTail: promptTail) : ThinkingSplitter()
                for await item in raw {
                    switch item {
                    case .chunk(let text):
                        for event in splitter.consume(text) { continuation.yield(event) }
                    case .reasoning(let text):
                        // A model whose configuration declares its reasoning frame gets
                        // its thinking delivered here, already without the tags.
                        continuation.yield(.reasoning(text))
                    case .steering:
                        // Only a ChatSession submits steering; this loop never does.
                        break
                    case .info(let info):
                        for event in splitter.finish() { continuation.yield(event) }
                        continuation.yield(
                            .finished(Self.stats(from: info, speculative: speculative)))
                    case .toolCall(let call):
                        // The text that encoded this call is already withheld by the
                        // library's stream decoder, so nothing here has to strip it.
                        continuation.yield(.toolCall(ToolBridge.engineCall(from: call)))
                    case .rejectedToolCall(let rejected):
                        // Tool-call-shaped output that did not parse. Logged rather than
                        // shown when tools were declared: as text it is protocol noise, and as
                        // a call it is a lie. Without tools it is the reply (see ReplyRouter).
                        AppLog.write("rejected tool call: \(rejected)")
                        if options.tools?.isEmpty ?? true {
                            continuation.yield(.text(rejected.rawTextPreview))
                        }
                    }
                }
                for event in splitter.finish() { continuation.yield(event) }
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    private static func stats(
        from info: GenerateCompletionInfo, speculative: Bool
    ) -> GenerationStats {
        var stats = GenerationStats()
        stats.generatedTokens = info.generationTokenCount
        stats.promptTokens = info.totalPromptTokenCount
        stats.tokensPerSecond = info.generateTime > 0 ? info.tokensPerSecond : 0
        stats.promptTokensPerSecond = info.promptTime > 0 ? info.promptTokensPerSecond : 0
        stats.speculative = speculative
        if let telemetry = info.speculativeDecodingTelemetry {
            stats.acceptedPerStep = telemetry.meanAcceptedDraftTokensPerRound
        }
        return stats
    }
}
