import Foundation
import FeyntInference

typealias EngineTurn = FeyntInference.EngineTurn
typealias EngineToolCall = FeyntInference.EngineToolCall
typealias EngineEvent = FeyntInference.EngineEvent
typealias GenerationStats = FeyntInference.GenerationStats
typealias ThinkingSplitter = FeyntInference.ThinkingSplitter
typealias ReplyRouter = FeyntInference.ReplyRouter
typealias ToolBridge = FeyntInference.ToolBridge

/// Per-request knobs. A struct rather than loose parameters so the API server can honour
/// OpenAI fields without widening the protocol every time a client sends a new one.
struct GenerationOptions: Sendable {
    var maxTokens: Int = 4096
    /// Greedy by default. The DFlash loop only verifies greedily, so any other default
    /// silently routed every request that did not name a temperature onto the slow path —
    /// speculation was never engaged and the menu bar still claimed it was.
    var temperature: Float = 0
    var thinking: Bool = false
    /// How hard to reason when `thinking` is on: `low`, `high` or `xhigh`, as Qwen4's chat
    /// template names them. Nil leaves the template's own default.
    var reasoningEffort: String? = nil

    /// What the chat template reads. The effort goes in only with thinking on: Qwen4's
    /// template refuses `enable_thinking=false` together with an effort, and a template
    /// that knows no effort ignores the extra name.
    func thinkingContext(_ thinking: Bool) -> [String: any Sendable] {
        guard thinking else { return ["enable_thinking": false] }
        guard let reasoningEffort else { return ["enable_thinking": true] }
        return ["enable_thinking": true, "reasoning_effort": reasoningEffort]
    }

    /// OpenAI's `reasoning_effort` in this app's terms: nil for a value it does not know,
    /// `off` for the ones that mean no reasoning.
    static func effort(_ value: String?) -> String? {
        switch value?.lowercased() {
        case "none", "off", "minimal": return "off"
        case "low": return "low"
        case "medium", "high": return "high"
        case "xhigh", "max": return "xhigh"
        default: return nil
        }
    }
    /// OpenAI-shaped tool definitions, passed straight to the chat template. The model has
    /// to be told what exists before it can ask for it, and every model spells that
    /// differently — the template owns the spelling, not this app.
    var tools: [[String: any Sendable]]? = nil
    /// The model's cap on prompt plus reply, from its catalog entry; checked once the
    /// prompt is tokenised, since only then is its length known.
    var contextLimit: Int? = nil
    /// A JSON schema (or plain JSON) the answer must follow, enforced token by token. Such a
    /// request takes the plain MLX path; see `MLXEngine.constrained`.
    var responseFormat: ResponseFormat? = nil
}

enum EngineError: LocalizedError {
    case notLoaded
    case modelMissing(String)
    case loadFailed(String)
    case contextTooLong(prompt: Int, reply: Int, limit: Int)
    case noVision
    /// A request the active engine cannot serve; the text names what and why.
    case unsupported(String)
    /// The same for a limit of the model itself, which no setting lifts.
    case unsupportedByModel(String)

    var errorDescription: String? {
        switch self {
        case .notLoaded:
            return "No model is loaded."
        case .modelMissing(let path):
            return "Model directory not found: \(path)"
        case .loadFailed(let reason):
            return "Could not load the model: \(reason)"
        case .noVision:
            return "This model cannot read images: its checkpoint has no vision tower, or the "
                + "tower did not load (Feynt's log has the reason)."
        case .unsupported(let what):
            return "This mode does not support \(what). Switch the low-memory mode off in "
                + "Settings for this request."
        case .unsupportedByModel(let what):
            return what + " Use another model for this request."
        case .contextTooLong(let prompt, let reply, let limit):
            return "The prompt is \(prompt) tokens and the reply may take \(reply) more, but this "
                + "model is limited to \(limit) tokens to stay within its memory budget. Shorten "
                + "the input or use a larger model."
        }
    }
}

/// The seam between the UI and whatever runs the weights.
///
/// v1 is ``MLXEngine`` (MLX Swift in-process, MTP speculative decoding). A faster
/// block-diffusion drafter can replace the implementation behind this protocol without the
/// wizard, menu bar or chat knowing about it.
protocol InferenceEngine: AnyObject, Sendable {
    /// Load weights. `drafterDirectory` is optional: without a usable drafter the engine
    /// still generates, just without speculation.
    func load(modelDirectory: URL, drafterDirectory: URL?) async throws

    /// Release the weights and hand the memory back to the OS.
    func unload() async

    var isLoaded: Bool { get async }

    /// Whether the loaded pair actually speculates (a drafter can be present but unusable).
    var isSpeculative: Bool { get async }

    func generate(
        turns: [EngineTurn], options: GenerationOptions
    ) async throws -> AsyncStream<EngineEvent>
}

extension GenerationOptions {
    /// Throws when `promptTokens` plus the reply budget would pass the model's cap.
    func checkContext(promptTokens: Int) throws {
        guard let contextLimit, promptTokens + maxTokens > contextLimit else { return }
        throw EngineError.contextTooLong(prompt: promptTokens, reply: maxTokens, limit: contextLimit)
    }
}
