import FeyntInference
import Foundation

/// Adapts the shared streaming model to the menu bar and local API.
actor StreamingMoEEngine: InferenceEngine {
    private let engine: StreamingInferenceV1

    init(budgetBytes: Int) {
        engine = StreamingInferenceV1(budgetBytes: budgetBytes, log: { AppLog.write($0) })
    }

    var isLoaded: Bool { get async { await engine.isLoaded } }
    var isSpeculative: Bool { false }

    func load(modelDirectory: URL, drafterDirectory: URL?) async throws {
        guard ModelResolver.isInstalled(modelDirectory) else {
            throw EngineError.modelMissing(modelDirectory.path)
        }
        do {
            try await engine.load(modelDirectory: modelDirectory)
        } catch {
            throw EngineError.loadFailed(error.localizedDescription)
        }
    }

    func unload() async {
        do {
            try await engine.unload()
        } catch {
            AppLog.write("low-memory unload failed: \(error)")
        }
    }

    func generate(
        turns: [EngineTurn], options: GenerationOptions
    ) async throws -> AsyncStream<EngineEvent> {
        if turns.contains(where: { !$0.images.isEmpty }) {
            throw EngineError.unsupported("images: the low-memory mode has no vision tower")
        }
        if options.responseFormat != nil {
            throw EngineError.unsupported("a response schema: the low-memory mode decodes without a JSON mask")
        }
        if options.temperature > 0 {
            AppLog.write("low-memory mode decodes greedily; temperature \(options.temperature) ignored")
        }
        let requestID = UUID()
        let source: AsyncThrowingStream<EngineEvent, Error>
        do {
            source = try await engine.generate(
                requestID: requestID, turns: turns,
                options: .init(maxTokens: options.maxTokens, thinking: options.thinking,
                    reasoningEffort: options.reasoningEffort,
                               tools: options.tools, contextLimit: options.contextLimit))
        } catch StreamingInferenceV1.Failure.notLoaded {
            throw EngineError.notLoaded
        } catch StreamingInferenceV1.Failure.contextTooLong(let prompt, let reply, let limit) {
            throw EngineError.contextTooLong(prompt: prompt, reply: reply, limit: limit)
        }
        let (stream, continuation) = AsyncStream<EngineEvent>.makeStream()
        let task = Task {
            do {
                for try await event in source { continuation.yield(event) }
            } catch is CancellationError {
                // A cancelled consumer no longer needs results.
            } catch let failure as StreamingGenerationFailure {
                continuation.yield(.text("\n[generation failed: \(failure.cause)]"))
                continuation.yield(.finished(failure.stats))
            } catch {
                continuation.yield(.text("\n[generation failed: \(error)]"))
                continuation.yield(.finished(.init()))
            }
            continuation.finish()
        }
        continuation.onTermination = { termination in
            if case .cancelled = termination { task.cancel() }
        }
        return stream
    }
}
