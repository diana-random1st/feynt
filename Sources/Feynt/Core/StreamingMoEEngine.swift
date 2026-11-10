import Foundation
import FeyntStream
import MLXHuggingFace
import MLXLMCommon
import Tokenizers

/// Qwen3.6-35B-A3B in a memory budget: the core of the model stays resident, the routed
/// experts are read from the SSD as the router picks them (``Qwen35Runtime``). The low
/// memory mode in settings swaps this in for ``DFlashEngine``; nothing else in the app
/// knows which one it is talking to.
///
/// What it does not do, and says so instead of degrading quietly: images (the runtime
/// has no vision tower), JSON schemas (no logit mask), sampling (decode is greedy, the
/// same as the DFlash path's default). Prompts are read a token at a time, so a long one
/// takes a while; a conversation that only grows is not read twice (see `Session`).
actor StreamingMoEEngine: InferenceEngine {
    /// The process's memory target, the setting's 4 or 8 GB.
    let budgetBytes: Int
    /// Prompt plus reply; the KV cache for it is part of the budget.
    static let maxContext = 8192
    /// The app around the runtime: binary, Metal library, tokenizer, UI. The headless
    /// runtime adds 0.68 GB beyond its own buffers; the rest is room for the app's windows.
    static let processBytes = 900_000_000

    private var session: Session?
    /// The generation in flight. The runtime holds one conversation's state, so requests
    /// take turns: a new one waits for the previous stream to end or be cancelled.
    private var running: Task<Void, Never>?

    init(budgetBytes: Int) {
        self.budgetBytes = budgetBytes
    }

    var isLoaded: Bool { session != nil }
    var isSpeculative: Bool { false }

    // MARK: - Loading

    func load(modelDirectory: URL, drafterDirectory: URL?) async throws {
        guard ModelResolver.isInstalled(modelDirectory) else {
            throw EngineError.modelMissing(modelDirectory.path)
        }
        await unload()
        try Self.checkShape(directory: modelDirectory)
        let slots = Qwen35Runtime.slotsPerLayer(
            budgetBytes: budgetBytes, maxContext: Self.maxContext, processBytes: Self.processBytes)
        let started = Date()
        do {
            let tokenizer = try await #huggingFaceTokenizerLoader().load(from: modelDirectory)
            let runtime = try await Task.detached {
                try Qwen35Runtime(
                    directory: modelDirectory,
                    config: .init(slotsPerLayer: slots, maxContext: Self.maxContext))
            }.value
            session = Session(
                runtime: runtime, tokenizer: tokenizer,
                stops: Self.stopTokens(directory: modelDirectory, tokenizer: tokenizer),
                toolFormat: ToolBridge.format(directory: modelDirectory))
            AppLog.write(String(
                format: "loaded %@ in low-memory mode: %d GB budget, %d expert slots per layer, "
                    + "%.2f GB of weights and slots, %.1fs",
                modelDirectory.lastPathComponent, budgetBytes / 1_000_000_000, slots,
                Double(runtime.weightBytes) / 1e9, Date().timeIntervalSince(started)))
        } catch {
            throw EngineError.loadFailed(error.localizedDescription)
        }
    }

    /// The runtime is written for exactly this architecture; anything else would load and
    /// produce garbage, so it is refused up front.
    private static func checkShape(directory: URL) throws {
        guard let data = try? Data(contentsOf: directory.appending(component: "config.json")),
            let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { throw EngineError.loadFailed("config.json is missing or unreadable") }
        let text = root["text_config"] as? [String: Any] ?? root
        let type = text["model_type"] as? String ?? ""
        guard type.hasPrefix("qwen3_5_moe"), text["num_hidden_layers"] as? Int == 40,
            text["num_experts"] as? Int == 256, text["hidden_size"] as? Int == 2048
        else {
            throw EngineError.loadFailed(
                "low-memory mode runs Qwen3.6-35B-A3B only; this checkpoint is \(type)")
        }
    }

    /// EOS ids from the checkpoint's configs (an id or a list in either file) and the tokenizer.
    private static func stopTokens(directory: URL, tokenizer: any MLXLMCommon.Tokenizer) -> Set<Int> {
        var ids = Set<Int>()
        if let eos = tokenizer.eosTokenId { ids.insert(eos) }
        for file in ["config.json", "generation_config.json"] {
            guard let data = try? Data(contentsOf: directory.appending(component: file)),
                let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
            else { continue }
            for value in [root["eos_token_id"], (root["text_config"] as? [String: Any])?["eos_token_id"]] {
                if let id = value as? Int { ids.insert(id) }
                if let list = value as? [Int] { ids.formUnion(list) }
            }
        }
        return ids
    }

    func unload() async {
        guard session != nil else { return }
        running?.cancel()
        await running?.value
        running = nil
        session = nil
        AppLog.write("unloaded low-memory model")
    }

    // MARK: - Generation

    func generate(
        turns: [EngineTurn], options: GenerationOptions
    ) async throws -> AsyncStream<EngineEvent> {
        guard let session else { throw EngineError.notLoaded }
        if turns.contains(where: { !$0.images.isEmpty }) {
            throw EngineError.unsupported("images: the low-memory mode has no vision tower")
        }
        if options.responseFormat != nil {
            throw EngineError.unsupported("a response schema: the low-memory mode decodes without a JSON mask")
        }
        if options.temperature > 0 {
            AppLog.write("low-memory mode decodes greedily; temperature \(options.temperature) ignored")
        }
        let messages = DefaultMessageGenerator().generate(messages: ToolBridge.messages(from: turns))
        let prompt = try session.tokenizer.applyChatTemplate(
            messages: messages, tools: options.tools,
            additionalContext: ["enable_thinking": options.thinking])
        var limited = options
        limited.contextLimit = min(options.contextLimit ?? Self.maxContext, Self.maxContext)
        try limited.checkContext(promptTokens: prompt.count)

        let previous = running
        let cancel = CancelFlag()
        let (stream, continuation) = AsyncStream<EngineEvent>.makeStream()
        let maxTokens = options.maxTokens
        nonisolated(unsafe) let tools = options.tools
        running = Task.detached {
            await previous?.value
            await withCheckedContinuation { (finished: CheckedContinuation<Void, Never>) in
                // The runtime blocks and spins on the GPU, so it gets a thread of its own
                // rather than one from the cooperative pool.
                let thread = Thread {
                    session.run(prompt: prompt, maxTokens: maxTokens, tools: tools,
                                cancel: cancel, emit: { continuation.yield($0) })
                    continuation.finish()
                    finished.resume()
                }
                thread.qualityOfService = .userInitiated
                thread.start()
            }
        }
        continuation.onTermination = { _ in cancel.set() }
        return stream
    }
}

/// Set from any thread, read by the decode loop between tokens.
private final class CancelFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    func set() { lock.lock(); value = true; lock.unlock() }
    var isSet: Bool { lock.lock(); defer { lock.unlock() }; return value }
}

/// One conversation on the runtime. Only one thread uses it at a time (the engine chains
/// generations), so it needs no lock of its own.
private final class Session: @unchecked Sendable {
    let runtime: Qwen35Runtime
    let tokenizer: any MLXLMCommon.Tokenizer
    let stops: Set<Int>
    let toolFormat: ToolCallFormat
    /// Tokens the runtime's state already holds, in order. The DeltaNet state cannot be
    /// rewound, so a new prompt reuses it only when it starts with all of these.
    private var consumed: [Int] = []

    init(runtime: Qwen35Runtime, tokenizer: any MLXLMCommon.Tokenizer, stops: Set<Int>, toolFormat: ToolCallFormat) {
        self.runtime = runtime
        self.tokenizer = tokenizer
        self.stops = stops
        self.toolFormat = toolFormat
    }

    func run(prompt: [Int], maxTokens: Int, tools: [[String: any Sendable]]?, cancel: CancelFlag,
             emit: (EngineEvent) -> Void) {
        var splitter = ThinkingSplitter()
        var detokenizer = NaiveStreamingDetokenizer(tokenizer: tokenizer)
        let toolCalls = ToolCallProcessor(format: toolFormat, tools: tools)
        func forward(_ outputs: [ToolCallProcessor.Output]) {
            for output in outputs {
                switch output {
                case .response(let text):
                    for event in splitter.consume(text) { emit(event) }
                case .toolCall(let call):
                    emit(.toolCall(ToolBridge.engineCall(from: call)))
                case .rejectedToolCall(let rejected):
                    AppLog.write("rejected tool call: \(rejected)")
                }
            }
        }

        var stats = GenerationStats()
        stats.promptTokens = prompt.count
        do {
            // Reuse the state when the prompt extends what it already holds, keeping at
            // least the last prompt token to run for the first logits.
            var start = 0
            if consumed.count < prompt.count, Array(prompt.prefix(consumed.count)) == consumed {
                start = consumed.count
            } else {
                runtime.reset()
                consumed = []
            }
            stats.cachedPromptTokens = start
            let readStarted = Date()
            var next = 0
            for i in start ..< prompt.count {
                if cancel.isSet { return }
                next = try runtime.step(token: prompt[i], wantLogits: i == prompt.count - 1) ?? next
                consumed.append(prompt[i])
            }
            let readSeconds = Date().timeIntervalSince(readStarted)
            let decodeStarted = Date()
            var generated = 0
            while generated < maxTokens, !stops.contains(next), !cancel.isSet {
                generated += 1
                detokenizer.append(token: next)
                if let chunk = detokenizer.next() { forward(toolCalls.processChunkOutputs(chunk)) }
                guard generated < maxTokens, runtime.position < StreamingMoEEngine.maxContext else { break }
                let token = next
                next = try runtime.step(token: token, wantLogits: true) ?? next
                consumed.append(token)
            }
            forward(toolCalls.processEOSOutputs())
            for event in splitter.finish() { emit(event) }
            let decodeSeconds = Date().timeIntervalSince(decodeStarted)
            stats.generatedTokens = generated
            if decodeSeconds > 0 { stats.tokensPerSecond = Double(generated) / decodeSeconds }
            if readSeconds > 0 { stats.promptTokensPerSecond = Double(prompt.count - start) / readSeconds }
            emit(.finished(stats))
        } catch {
            // A failed step leaves the state somewhere between two tokens.
            runtime.reset()
            consumed = []
            AppLog.write("low-memory generation failed: \(error)")
            for event in splitter.finish() { emit(event) }
            emit(.text("\n[generation failed: \(error)]"))
            emit(.finished(stats))
        }
    }
}
