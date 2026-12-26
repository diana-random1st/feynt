import FeyntInference
import FeyntNeutrino
import Foundation

/// Runs Neutrino-2, whose packed weights only Fermion's own Metal library reads, on the
/// ``FeyntNeutrino`` runtime.
actor NeutrinoEngine: InferenceEngine {
    private let contextLength: Int
    private var runtime: NeutrinoRuntime?
    /// The generation in flight. The runtime holds one live conversation, so requests take
    /// turns: a new one waits for the previous one to end or be cancelled.
    private var running: Task<Void, Never>?
    private var active: [UUID: NeutrinoCancellation] = [:]

    static let weightsFile = "neutrino-2-mac.weights"
    static let draftFile = "neutrino-2-draft-mac-v4.weights"

    /// Fermion builds the library and its kernels for macOS 15; Feynt itself runs from 14.
    static var isSupported: Bool {
        if #available(macOS 15, *) { return true }
        return false
    }

    init(contextLength: Int) {
        self.contextLength = contextLength
    }

    var isLoaded: Bool { runtime != nil }
    var isSpeculative: Bool { runtime?.hasDraft ?? false }

    /// The library and its kernels sit beside the executable in the app. A build run outside
    /// a bundle names their folder in `FEYNT_NEUTRINO_RUNTIME`.
    private static var libraryFolder: URL? {
        if let path = ProcessInfo.processInfo.environment["FEYNT_NEUTRINO_RUNTIME"] {
            return URL(fileURLWithPath: path, isDirectory: true)
        }
        return Bundle.main.executableURL?.deletingLastPathComponent()
    }

    func load(modelDirectory: URL, drafterDirectory: URL?) async throws {
        guard ModelResolver.isInstalled(modelDirectory) else { throw EngineError.modelMissing(modelDirectory.path) }
        guard Self.isSupported else { throw EngineError.loadFailed("Neutrino-2 needs macOS 15 or later") }
        guard let folder = Self.libraryFolder else { throw EngineError.loadFailed("the app has no executable folder") }
        await unload()
        var kernels = "fermion_n2_m32.metallib"
        if #available(macOS 26, *) { kernels = "fermion_n2.metallib" }
        let files = NeutrinoFiles(
            library: folder.appending(path: "libfermion_n2.dylib"), metallib: folder.appending(path: kernels),
            weights: modelDirectory.appending(path: Self.weightsFile),
            draft: drafterDirectory?.appending(path: Self.draftFile),
            tokenizer: modelDirectory.appending(path: "tokenizer.json"),
            cache: Paths.home.appending(path: "Library/Caches/Feynt/neutrino", directoryHint: .isDirectory))
        let length = contextLength
        let started = Date()
        do {
            let loaded = try await Task.detached { try NeutrinoRuntime(files: files, contextLength: length) }.value
            runtime = loaded
            AppLog.write(String(
                format: "loaded %@, drafts %@, %.1fs", modelDirectory.lastPathComponent,
                loaded.hasDraft ? "on" : "off", Date().timeIntervalSince(started)))
        } catch {
            throw EngineError.loadFailed(error.localizedDescription)
        }
    }

    func unload() async {
        runtime = nil
        active.values.forEach { $0.cancel() }
        await running?.value
        running = nil
    }

    func generate(turns: [EngineTurn], options: GenerationOptions) async throws -> AsyncStream<EngineEvent> {
        guard let runtime else { throw EngineError.notLoaded }
        if turns.contains(where: { !$0.images.isEmpty }) { throw EngineError.noVision }
        if options.responseFormat != nil {
            throw EngineError.unsupportedByModel("Neutrino-2 cannot be held to a response schema.")
        }
        let request = Self.request(options)
        let prompt = runtime.prompt(messages: turns.map(Self.message), options: request)
        try options.checkContext(promptTokens: prompt.tokens.count)

        let (stream, continuation) = AsyncStream<EngineEvent>.makeStream()
        let id = UUID()
        let cancellation = NeutrinoCancellation()
        active[id] = cancellation
        continuation.onTermination = { termination in
            if case .cancelled = termination { cancellation.cancel() }
        }
        let previous = running
        running = Task.detached { [weak self] in
            await previous?.value
            await withCheckedContinuation { (finished: CheckedContinuation<Void, Never>) in
                // The runtime blocks on the GPU. Give it a dedicated thread.
                let thread = Thread {
                    Self.run(runtime, prompt, request, cancellation, continuation)
                    finished.resume()
                }
                thread.qualityOfService = .userInitiated
                thread.start()
            }
            await self?.finished(id)
        }
        return stream
    }

    private func finished(_ id: UUID) { active[id] = nil }

    private static func run(
        _ runtime: NeutrinoRuntime, _ prompt: NeutrinoPrompt, _ options: NeutrinoOptions,
        _ cancellation: NeutrinoCancellation, _ continuation: AsyncStream<EngineEvent>.Continuation
    ) {
        defer { continuation.finish() }
        guard !cancellation.isCancelled else { return }
        do {
            let stats = try runtime.generate(prompt, options: options, isCancelled: { cancellation.isCancelled }) {
                switch $0 {
                case .text(let text): continuation.yield(.text(text))
                case .reasoning(let text): continuation.yield(.reasoning(text))
                case .toolCall(let call):
                    continuation.yield(.toolCall(EngineToolCall(
                        id: "call_" + UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(24).lowercased(),
                        name: call.name, argumentsJSON: call.argumentsJSON)))
                }
            }
            continuation.yield(.finished(Self.stats(stats, speculative: options.drafting && runtime.hasDraft)))
        } catch {
            AppLog.write("neutrino generation failed: \(error.localizedDescription)")
            continuation.yield(.text("\n[generation failed: \(error.localizedDescription)]"))
            continuation.yield(.finished(.init()))
        }
    }

    // MARK: - Feynt's terms in the runtime's

    static func request(_ options: GenerationOptions) -> NeutrinoOptions {
        var request = NeutrinoOptions()
        request.maxTokens = options.maxTokens
        request.temperature = options.temperature
        if options.thinking {
            switch options.reasoningEffort {
            case "low": request.effort = .low
            case "high": request.effort = .high
            case "xhigh": request.effort = .xhigh
            default: request.effort = .medium
            }
        }
        if let tools = options.tools, !tools.isEmpty,
            let json = try? JSONSerialization.data(withJSONObject: tools, options: .withoutEscapingSlashes)
        {
            request.toolsJSON = String(decoding: json, as: UTF8.self)
        }
        return request
    }

    static func message(_ turn: EngineTurn) -> NeutrinoMessage {
        let role: NeutrinoMessage.Role
        switch turn.role {
        case .system: role = .system
        case .user: role = .user
        case .assistant: role = .assistant
        case .tool: role = .tool
        }
        return NeutrinoMessage(
            role: role, content: turn.content,
            calls: turn.toolCalls.map { .init(id: $0.id, name: $0.name, argumentsJSON: $0.argumentsJSON) },
            toolCallID: turn.toolCallID, toolName: turn.toolName, reasoning: turn.reasoning)
    }

    private static func stats(_ stats: NeutrinoStats, speculative: Bool) -> GenerationStats {
        var out = GenerationStats()
        out.promptTokens = stats.promptTokens
        out.cachedPromptTokens = stats.cachedTokens
        out.generatedTokens = stats.generatedTokens
        if stats.decodeSeconds > 0 { out.tokensPerSecond = Double(stats.generatedTokens) / stats.decodeSeconds }
        if stats.readSeconds > 0 {
            out.promptTokensPerSecond = Double(stats.promptTokens - stats.cachedTokens) / stats.readSeconds
        }
        out.speculative = speculative
        if stats.draftPasses > 0 { out.acceptedPerStep = Double(stats.acceptedDrafts) / Double(stats.draftPasses) }
        out.draftSeconds = stats.draftMS / 1000
        out.verifySeconds = stats.verifyMS / 1000
        out.roundCount = stats.draftPasses
        return out
    }
}

/// Set from any thread, read by the decode loop between tokens.
private final class NeutrinoCancellation: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    func cancel() { lock.withLock { value = true } }
    var isCancelled: Bool { lock.withLock { value } }
}
