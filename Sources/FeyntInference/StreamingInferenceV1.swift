import Foundation
import FeyntStream
import MLXHuggingFace
import MLXLMCommon
import Tokenizers

/// In-process inference using the SSD-streaming Qwen3.6-35B-A3B Metal runtime.
public actor StreamingInferenceV1 {
    public static let contractVersion = 1

    public struct Capabilities: Sendable {
        public let architecture = "Qwen3.6-35B-A3B"
        public let contextLimit = StreamingInferenceV1.maxContext
        public let supportsReasoning = true
        public let supportsToolCalls = true
        public let supportsVision = false
        public let supportsStructuredOutput = false
        public let supportsSampling = false
        public let supportsDecide = false
    }

    public struct Options: Sendable {
        public var maxTokens: Int
        public var thinking: Bool
        /// The template's reasoning level; read only with `thinking` on.
        public var reasoningEffort: String?
        public var tools: [[String: any Sendable]]?
        public var contextLimit: Int?

        public init(
            maxTokens: Int = 4096, thinking: Bool = false, reasoningEffort: String? = nil,
            tools: [[String: any Sendable]]? = nil, contextLimit: Int? = nil
        ) {
            self.maxTokens = maxTokens
            self.thinking = thinking
            self.reasoningEffort = reasoningEffort
            self.tools = tools
            self.contextLimit = contextLimit
        }
    }

    public enum Failure: LocalizedError {
        case notLoaded
        case lifecycleBusy
        case invalidRequest
        case invalidCheckpoint(String)
        case duplicateRequest(UUID)
        case imagesUnsupported
        case contextTooLong(prompt: Int, reply: Int, limit: Int)

        public var errorDescription: String? {
            switch self {
            case .notLoaded: return "No model is loaded."
            case .lifecycleBusy: return "A model is loading or unloading."
            case .invalidRequest: return "The prompt must be nonempty and maxTokens must be positive."
            case .invalidCheckpoint(let detail): return detail
            case .duplicateRequest(let id): return "Inference request already exists: \(id)."
            case .imagesUnsupported: return "The low-memory mode has no vision tower."
            case .contextTooLong(let prompt, let reply, let limit):
                return "Prompt (\(prompt) tokens) and reply (\(reply) tokens) exceed the \(limit)-token limit."
            }
        }
    }

    public nonisolated let capabilities = Capabilities()
    /// The process's memory target, the setting's 4 or 8 GB.
    private let budgetBytes: Int
    /// Prompt plus reply; the KV cache for it is part of the budget.
    fileprivate static let maxContext = 8192
    /// The app around the runtime: binary, Metal library, tokenizer, UI. The headless
    /// runtime adds 0.68 GB beyond its own buffers; the rest is room for the app's windows.
    private static let processBytes = 900_000_000

    private var session: Session?
    /// The generation in flight. The runtime holds one conversation's state, so requests
    /// take turns: a new one waits for the previous stream to end or be cancelled.
    private var running: Task<Void, Never>?

    private let log: @Sendable (String) -> Void
    private var requests: [UUID: CancelFlag] = [:]
    private var changingModel = false

    public init(budgetBytes: Int, log: @escaping @Sendable (String) -> Void = { _ in }) {
        self.budgetBytes = budgetBytes
        self.log = log
    }

    public var isLoaded: Bool { session != nil && !changingModel }

    // MARK: - Loading

    public func load(modelDirectory: URL) async throws {
        guard !changingModel else { throw Failure.lifecycleBusy }
        changingModel = true
        defer { changingModel = false }
        await releaseModel()
        try Self.checkShape(directory: modelDirectory)
        let slots = Qwen35Runtime.slotsPerLayer(
            budgetBytes: budgetBytes, maxContext: Self.maxContext, processBytes: Self.processBytes)
        let started = Date()
        try Task.checkCancellation()
        let tokenizer = try await #huggingFaceTokenizerLoader().load(from: modelDirectory)
        try Task.checkCancellation()
        let runtime = try await Task.detached {
            try Qwen35Runtime(
                directory: modelDirectory,
                config: .init(slotsPerLayer: slots, maxContext: Self.maxContext))
        }.value
        try Task.checkCancellation()
        session = Session(
            runtime: runtime, tokenizer: tokenizer,
            stops: Self.stopTokens(directory: modelDirectory, tokenizer: tokenizer),
            toolFormat: ToolBridge.format(directory: modelDirectory), log: log)
        log(String(
            format: "loaded %@ in low-memory mode: %d GB budget, %d expert slots per layer, "
                + "%.2f GB of weights and slots, %.1fs",
            modelDirectory.lastPathComponent, budgetBytes / 1_000_000_000, slots,
            Double(runtime.weightBytes) / 1e9, Date().timeIntervalSince(started)))
    }

    /// The runtime is written for exactly this architecture; anything else would load and
    /// produce garbage, so it is refused up front.
    private static func checkShape(directory: URL) throws {
        guard let data = try? Data(contentsOf: directory.appending(component: "config.json")),
            let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { throw Failure.invalidCheckpoint("config.json is missing or unreadable at \(directory.path)") }
        let text = root["text_config"] as? [String: Any] ?? root
        let type = text["model_type"] as? String ?? ""
        guard type.hasPrefix("qwen3_5_moe"), text["num_hidden_layers"] as? Int == 40,
            text["num_experts"] as? Int == 256, text["hidden_size"] as? Int == 2048
        else {
            throw Failure.invalidCheckpoint(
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

    public func unload() async throws {
        guard !changingModel else { throw Failure.lifecycleBusy }
        changingModel = true
        defer { changingModel = false }
        await releaseModel()
    }

    private func releaseModel() async {
        guard session != nil else { return }
        requests.values.forEach { $0.set() }
        await running?.value
        running = nil
        requests.removeAll()
        session = nil
        log("unloaded low-memory model")
    }

    /// Signal cancellation for a queued or active generation. Decode checks between tokens.
    public func cancel(requestID: UUID) {
        requests[requestID]?.set()
    }

    /// Generation runs in-process and serializes access to the model's conversation state.
    public func generate(
        requestID: UUID, turns: [EngineTurn], options: Options = .init()
    ) throws -> AsyncThrowingStream<EngineEvent, Error> {
        guard !changingModel else { throw Failure.lifecycleBusy }
        guard let session else { throw Failure.notLoaded }
        guard requests[requestID] == nil else { throw Failure.duplicateRequest(requestID) }
        guard options.maxTokens > 0, !turns.isEmpty else { throw Failure.invalidRequest }
        guard !turns.contains(where: { !$0.images.isEmpty }) else { throw Failure.imagesUnsupported }
        let messages = DefaultMessageGenerator().generate(messages: ToolBridge.messages(from: turns))
        // Qwen4's template raises on an effort beside `enable_thinking=false`.
        var templateContext: [String: any Sendable] = ["enable_thinking": options.thinking]
        if options.thinking, let effort = options.reasoningEffort { templateContext["reasoning_effort"] = effort }
        let prompt = try session.tokenizer.applyChatTemplate(
            messages: messages, tools: options.tools, additionalContext: templateContext)
        let limit = min(options.contextLimit ?? Self.maxContext, Self.maxContext)
        guard limit >= prompt.count, options.maxTokens <= limit - prompt.count else {
            throw Failure.contextTooLong(prompt: prompt.count, reply: options.maxTokens, limit: limit)
        }
        guard !prompt.isEmpty else { throw Failure.invalidRequest }

        let previous = running
        let cancel = CancelFlag()
        let (stream, continuation) = AsyncThrowingStream<EngineEvent, Error>.makeStream()
        let maxTokens = options.maxTokens
        let tools = options.tools
        requests[requestID] = cancel
        running = Task.detached { [weak self] in
            await previous?.value
            await withCheckedContinuation { (finished: CheckedContinuation<Void, Never>) in
                // The runtime blocks on the GPU. Give it a dedicated thread.
                let thread = Thread {
                    defer { finished.resume() }
                    do {
                        try session.run(prompt: prompt, maxTokens: maxTokens, tools: tools,
                                        cancel: cancel, emit: { continuation.yield($0) })
                        continuation.finish()
                    } catch {
                        continuation.finish(throwing: error)
                    }
                }
                thread.qualityOfService = .userInitiated
                thread.start()
            }
            await self?.requestFinished(requestID)
        }
        continuation.onTermination = { _ in cancel.set() }
        return stream
    }

    private func requestFinished(_ id: UUID) {
        requests[id] = nil
    }
}

package struct StreamingGenerationFailure: LocalizedError {
    package let cause: any Error
    package let stats: GenerationStats

    package var errorDescription: String? { cause.localizedDescription }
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
    let log: @Sendable (String) -> Void
    /// Tokens the runtime's state already holds, in order. The DeltaNet state cannot be
    /// rewound, so a new prompt reuses it only when it starts with all of these.
    private var consumed: [Int] = []

    init(
        runtime: Qwen35Runtime, tokenizer: any MLXLMCommon.Tokenizer, stops: Set<Int>,
        toolFormat: ToolCallFormat, log: @escaping @Sendable (String) -> Void
    ) {
        self.runtime = runtime
        self.tokenizer = tokenizer
        self.stops = stops
        self.toolFormat = toolFormat
        self.log = log
    }

    func run(prompt: [Int], maxTokens: Int, tools: [[String: any Sendable]]?, cancel: CancelFlag,
             emit: (EngineEvent) -> Void) throws {
        guard !cancel.isSet else { throw CancellationError() }
        var splitter = ThinkingSplitter(promptTail: tokenizer.decode(tokenIds: Array(prompt.suffix(8))))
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
                    log("rejected tool call: \(rejected)")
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
                if cancel.isSet { throw CancellationError() }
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
                guard generated < maxTokens, runtime.position < StreamingInferenceV1.maxContext else { break }
                let token = next
                next = try runtime.step(token: token, wantLogits: true) ?? next
                consumed.append(token)
            }
            if cancel.isSet { throw CancellationError() }
            forward(toolCalls.processEOSOutputs())
            for event in splitter.finish() { emit(event) }
            let decodeSeconds = Date().timeIntervalSince(decodeStarted)
            stats.generatedTokens = generated
            if decodeSeconds > 0 { stats.tokensPerSecond = Double(generated) / decodeSeconds }
            if readSeconds > 0 { stats.promptTokensPerSecond = Double(prompt.count - start) / readSeconds }
            emit(.finished(stats))
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            // A failed step leaves the state somewhere between two tokens.
            runtime.reset()
            consumed = []
            log("low-memory generation failed: \(error)")
            for event in splitter.finish() { emit(event) }
            throw StreamingGenerationFailure(cause: error, stats: stats)
        }
    }
}
