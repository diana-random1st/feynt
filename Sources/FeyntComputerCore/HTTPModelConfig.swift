import Foundation

/// Which model backend Freefall talks to.
public enum ModelBackend: String, Codable, Sendable, CaseIterable {
    /// The local Claude Code CLI (`ClaudeSession`).
    case claudeCode
    /// Any Anthropic Messages-compatible HTTP API with an API key: Anthropic, MiniMax, DeepSeek, Kimi,
    /// OpenRouter, … (`HTTPModelSession`).
    case anthropicAPI
    /// A local Ollama server through its native `/api/chat` endpoint (`HTTPModelSession`).
    case ollama
    /// Any OpenAI Chat Completions-compatible HTTP API: OpenAI, Google Gemini, Groq, LM Studio, vLLM, …
    /// (`HTTPModelSession`).
    case openAI
    /// The local OpenCode CLI, run as a background server (`OpenCodeSession`): OpenCode's free models and
    /// any provider signed in to OpenCode.
    case openCode
}

/// How the API key is sent to an Anthropic Messages-compatible API. (OpenAI-compatible APIs always get
/// `Authorization: Bearer`.) Anthropic's own API only ever gets `x-api-key`, whatever this says.
public enum APIKeyHeader: String, Codable, Sendable, CaseIterable {
    /// `x-api-key: <key>` (Anthropic, MiniMax, DeepSeek).
    case xAPIKey
    /// `Authorization: Bearer <key>` (Kimi, OpenRouter).
    case bearer
    /// Both headers: works with most gateways when the right one isn't known.
    case both

    /// `.xAPIKey` for Anthropic's own API (`*.anthropic.com`), `.both` for everything else.
    public static func defaultHeader(for baseURL: URL) -> APIKeyHeader {
        HTTPModelConfig.isAnthropicHost(baseURL) ? .xAPIKey : .both
    }
}

/// Everything `HTTPModelSession` needs to talk to one model. Read from the session's config provider at
/// `start()` and at the beginning of every turn, so edits (a new API key, another model) apply to the next turn.
///
/// The API key is never part of `description`, `debugDescription` or the reflection mirror, so logging or
/// dumping a config cannot leak it.
public struct HTTPModelConfig: Sendable, Equatable {
    /// `.anthropicAPI`, `.openAI` or `.ollama` (`.claudeCode` is rejected by `HTTPModelSession`).
    public var backend: ModelBackend
    /// e.g. `https://api.minimax.io/anthropic`, `https://api.anthropic.com`, `https://api.openai.com/v1`,
    /// `http://localhost:11434`. `/v1/messages` (Anthropic), `/chat/completions` (OpenAI) or `/api/chat`
    /// (Ollama) is appended.
    public var baseURL: URL
    public var model: String
    /// Sent as `apiKeyHeader` says (Anthropic) or as `Authorization: Bearer` (OpenAI), whitespace trimmed.
    /// Empty for Ollama; optional for local OpenAI-compatible servers.
    public var apiKey: String
    /// How the key is sent to an Anthropic-compatible API (ignored by the other backends).
    public var apiKeyHeader: APIKeyHeader
    public var systemPrompt: String
    /// Ask the model not to think before answering (much lower latency on thinking models). Anthropic
    /// `thinking` / Ollama `think`; OpenAI-compatible APIs use `reasoningEffort` instead.
    public var disableThinking: Bool
    /// OpenAI-compatible APIs only: sent as `reasoning_effort` (`"low"`, `"none"`, …); nil = not sent.
    /// Dropped for the rest of the session when the server rejects it.
    public var reasoningEffort: String?
    /// Send screenshots to the model. When false (text-only models) each screenshot is replaced by a short
    /// note telling the model to use the element list. Also turned off automatically for the session when a
    /// server rejects images.
    public var sendsImages: Bool
    /// Extra HTTP headers for every model request (e.g. OpenRouter's `HTTP-Referer` / `X-Title`). They can't
    /// replace the authentication or content headers.
    public var extraHeaders: [String: String]
    public var maxTokens: Int
    /// Sampling temperature; nil = the server's default. Claude 5.5 models reject non-default values.
    public var temperature: Double?
    /// Send `cache_control` on the system block and the last user block (Anthropic prompt caching).
    public var promptCaching: Bool
    /// Ollama `keep_alive` (how long the model stays loaded after a request).
    public var ollamaKeepAlive: String
    /// Ollama `options.num_ctx`. Ollama's default context is too small for Freefall's prompts. Also the
    /// context size assumed for local OpenAI-compatible servers (LM Studio) when budgeting the history.
    public var ollamaContextLength: Int
    /// Idle timeout for a request (no bytes received for this long fails the turn).
    public var requestTimeout: TimeInterval
    /// Strip the element lists from older `<screen>` blocks in the history, keeping their header, the
    /// results of the commands and the user's words. Keeps long conversations inside small context windows.
    public var compactOlderScreens: Bool
    /// Upper bound for the (pessimistically) estimated size of the conversation sent with each request.
    /// When a turn would exceed it, older screens are compacted first, then the oldest turns are dropped,
    /// so long tasks never overflow the model's context window. nil = automatic (see `effectiveHistoryTokenBudget`).
    public var historyTokenBudget: Int?
    /// An example exchange (a user message and the reply to it) sent before the conversation on every
    /// request; not part of the history, so trimming never drops it. Some models (DeepSeek on MiniMax)
    /// drift into their native tool-call markup instead of plain command lines without one; a single
    /// example fixes that. Empty = none.
    public var exampleUser = ""
    public var exampleReply = ""
    /// OpenAI backend only: send the commands as tools (`ComputerTools`) and turn the model's tool calls
    /// back into command lines. For models tuned to call tools, which otherwise wrap the command lines in
    /// their tool-call markup. The system prompt must be `SystemPrompt.build(tools: true)`.
    public var computerTools = false

    /// - Parameters:
    ///   - apiKeyHeader: nil = `APIKeyHeader.defaultHeader(for: baseURL)`.
    ///   - promptCaching: nil = on only for Anthropic's own API (`*.anthropic.com`).
    ///   - compactOlderScreens: nil = on for Ollama and OpenAI-compatible servers on this Mac or the local
    ///     network (small context windows), off otherwise.
    public init(backend: ModelBackend, baseURL: URL, model: String, apiKey: String = "", systemPrompt: String,
                disableThinking: Bool = true, maxTokens: Int = 1024, temperature: Double? = nil,
                promptCaching: Bool? = nil, ollamaKeepAlive: String = "30m", ollamaContextLength: Int = 16384,
                requestTimeout: TimeInterval = 60, compactOlderScreens: Bool? = nil, historyTokenBudget: Int? = nil,
                apiKeyHeader: APIKeyHeader? = nil, reasoningEffort: String? = nil, sendsImages: Bool = true,
                extraHeaders: [String: String] = [:]) {
        self.backend = backend
        self.baseURL = baseURL
        self.model = model
        self.apiKey = apiKey
        self.apiKeyHeader = apiKeyHeader ?? APIKeyHeader.defaultHeader(for: baseURL)
        self.systemPrompt = systemPrompt
        self.disableThinking = disableThinking
        self.reasoningEffort = reasoningEffort
        self.sendsImages = sendsImages
        self.extraHeaders = extraHeaders
        self.maxTokens = maxTokens
        self.temperature = temperature
        self.promptCaching = promptCaching ?? Self.defaultPromptCaching(backend: backend, baseURL: baseURL)
        self.ollamaKeepAlive = ollamaKeepAlive
        self.ollamaContextLength = ollamaContextLength
        self.requestTimeout = requestTimeout
        self.historyTokenBudget = historyTokenBudget
        self.compactOlderScreens = compactOlderScreens
            ?? (backend == .ollama || (backend == .openAI && Self.isLocalNetwork(baseURL)))
    }

    /// Ollama, or an OpenAI-compatible server on this Mac or the local network (LM Studio, llama.cpp on a
    /// GPU box…): local models run with small context windows.
    var hasSmallContextWindow: Bool {
        backend == .ollama || (backend == .openAI && isLocalNetworkHost)
    }

    /// The history budget in estimated tokens: `historyTokenBudget`, or for local servers what fits in
    /// `ollamaContextLength` next to the system prompt and the reply, or 120 000 for remote APIs
    /// (~90k real tokens: inside every current model's window, and far beyond normal conversations).
    public var effectiveHistoryTokenBudget: Int {
        if let historyTokenBudget { return max(1, historyTokenBudget) }
        guard hasSmallContextWindow else { return 120_000 }
        let budget = ollamaContextLength - max(1, maxTokens) - HTTPModelHistory.estimatedTokens(systemPrompt) - 256
        return max(1, budget)
    }

    /// Prompt caching is worth its breakpoints on Anthropic's own API; other hosts cache automatically or
    /// may not accept `cache_control`.
    public static func defaultPromptCaching(backend: ModelBackend, baseURL: URL) -> Bool {
        backend == .anthropicAPI && isAnthropicHost(baseURL)
    }

    /// True for Anthropic's own API (`anthropic.com` and its subdomains, also spelled with a trailing dot).
    public static func isAnthropicHost(_ url: URL) -> Bool {
        let host = normalizedHost(url)
        return host == "anthropic.com" || host.hasSuffix(".anthropic.com")
    }

    /// The URL's host lowercased, without the trailing dot(s) of a fully qualified name
    /// (`API.Anthropic.com.` → `api.anthropic.com`), so every host comparison sees one spelling.
    public static func normalizedHost(_ url: URL) -> String {
        var host = (url.host ?? "").lowercased()
        while host.hasSuffix(".") { host.removeLast() }
        return host
    }

    /// `url` without anything that may carry a credential: user name, password, query and fragment
    /// (`https://user:token@gw/v1?key=…` → `https://gw/v1`). For logs, debug output and descriptions.
    public static func redactedURLString(_ url: URL) -> String {
        guard var components = URLComponents(url: url, resolvingAgainstBaseURL: false) else { return "<invalid URL>" }
        let hadSecrets = components.user != nil || components.password != nil || components.query != nil
            || components.fragment != nil
        components.user = nil
        components.password = nil
        components.query = nil
        components.fragment = nil
        guard let string = components.string else { return "<invalid URL>" }
        return hadSecrets ? string + " (credentials removed)" : string
    }

    /// The base URL as `redactedURLString` prints it.
    public var redactedBaseURL: String { Self.redactedURLString(baseURL) }

    /// Who the user is talking to, for messages: "MiniMax", "DeepSeek", "Kimi", "OpenRouter", "OpenAI",
    /// "Google Gemini", "Groq", "Anthropic", "Ollama", "LM Studio" or the host name.
    public var providerName: String {
        if backend == .ollama { return "Ollama" }
        if backend == .openCode { return "OpenCode" }
        let host = Self.normalizedHost(baseURL)
        func matches(_ domains: String...) -> Bool {
            domains.contains { host == $0 || host.hasSuffix("." + $0) }
        }
        if matches("minimax.io", "minimaxi.com", "minimax.chat") { return "MiniMax" }
        if matches("anthropic.com") { return "Anthropic" }
        if matches("deepseek.com") { return "DeepSeek" }
        if matches("moonshot.ai", "moonshot.cn") { return "Kimi" }
        if matches("openrouter.ai") { return "OpenRouter" }
        if matches("openai.com") { return "OpenAI" }
        if host == "generativelanguage.googleapis.com" { return "Google Gemini" }
        if matches("groq.com") { return "Groq" }
        if isLoopbackHost {
            if baseURL.port == 1234 { return "LM Studio" }
            if baseURL.port == 11434 { return "Ollama" }
        }
        return host.isEmpty ? "The model server" : host
    }

    /// `host` or `host:port` of the base URL.
    var hostDescription: String {
        let host = baseURL.host ?? baseURL.absoluteString
        if let port = baseURL.port { return "\(host):\(port)" }
        return host
    }

    /// True when the server runs on this Mac.
    var isLoopbackHost: Bool { Self.isLoopback(baseURL) }

    /// True for `localhost` (and `*.localhost`), `127.x.x.x` and `::1`.
    public static func isLoopback(_ url: URL) -> Bool {
        let host = normalizedHost(url)
        if host == "localhost" || host.hasSuffix(".localhost") || host == "::1" || host == "[::1]" { return true }
        guard let octets = ipv4Octets(host) else { return false }
        return octets[0] == 127
    }

    /// True when the server is on this Mac or the local network, where OpenAI-compatible servers usually run
    /// without an API key and plain `http://` is normal.
    var isLocalNetworkHost: Bool { Self.isLocalNetwork(baseURL) }

    /// True for loopback hosts, `*.local`, `*.lan`, `*.home.arpa`, private and link-local IPv4 ranges
    /// (10/8, 172.16/12, 192.168/16, 169.254/16) and private or link-local IPv6 addresses (fc00::/7,
    /// fe80::/10). Exact matches only: `localhost.example.com` or `api.localai.app` are not local.
    public static func isLocalNetwork(_ url: URL) -> Bool {
        if isLoopback(url) { return true }
        let host = normalizedHost(url)
        if host.hasSuffix(".local") || host.hasSuffix(".lan") || host.hasSuffix(".home.arpa") { return true }
        if host.contains(":") {
            let address = host.trimmingCharacters(in: CharacterSet(charactersIn: "[]"))
            return address.hasPrefix("fc") || address.hasPrefix("fd") || address.hasPrefix("fe8")
                || address.hasPrefix("fe9") || address.hasPrefix("fea") || address.hasPrefix("feb")
        }
        guard let octets = ipv4Octets(host) else { return false }
        switch (octets[0], octets[1]) {
        case (10, _), (192, 168), (169, 254): return true
        case (172, let second): return (16...31).contains(second)
        default: return false
        }
    }

    /// The four octets of a dotted IPv4 address, or nil for anything else.
    private static func ipv4Octets(_ host: String) -> [Int]? {
        let parts = host.split(separator: ".", omittingEmptySubsequences: false)
        let octets = parts.compactMap { part -> Int? in
            guard !part.isEmpty, part.count <= 3, part.allSatisfy(\.isASCII), let value = Int(part), (0...255).contains(value) else {
                return nil
            }
            return value
        }
        return parts.count == 4 && octets.count == 4 ? octets : nil
    }

    var trimmedAPIKey: String { apiKey.trimmingCharacters(in: .whitespacesAndNewlines) }

    /// What is wrong with this configuration, if anything (checked by `start()` and before every turn).
    public func validationError() -> HTTPModelSessionError? {
        if let problem = endpointValidationError() { return problem }
        if model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { return .missingModel(provider: providerName) }
        return nil
    }

    /// The checks that don't need a model (listing models): backend, base URL and API key.
    func endpointValidationError() -> HTTPModelSessionError? {
        guard backend != .claudeCode else { return .unsupportedBackend }
        guard let scheme = baseURL.scheme?.lowercased(), scheme == "http" || scheme == "https",
              let host = baseURL.host, !host.isEmpty else {
            return .invalidBaseURL(provider: providerName)
        }
        if requiresAPIKey, trimmedAPIKey.isEmpty { return .missingAPIKey(provider: providerName) }
        // The key (and the screen) would cross the internet in cleartext.
        if scheme == "http", !trimmedAPIKey.isEmpty, !isLocalNetworkHost {
            return .insecureBaseURL(provider: providerName)
        }
        return nil
    }

    /// Whether requests need an API key: always for Anthropic-compatible APIs; for OpenAI-compatible ones
    /// unless the server is on this Mac or the local network; never for Ollama.
    public var requiresAPIKey: Bool {
        switch backend {
        case .anthropicAPI: return true
        case .openAI: return !isLocalNetworkHost
        case .ollama, .claudeCode, .openCode: return false
        }
    }
}

extension HTTPModelConfig: CustomStringConvertible, CustomDebugStringConvertible, CustomReflectable {
    public var description: String {
        "HTTPModelConfig(\(backend.rawValue), \(redactedBaseURL), model: \(model), apiKey: \(apiKey.isEmpty ? "none" : "<redacted>"))"
    }

    public var debugDescription: String { description }

    /// Header values are left out (only their names), in case someone puts a secret there; so are the parts
    /// of the base URL that can carry one (user, password, query).
    public var customMirror: Mirror {
        Mirror(self, children: [
            "backend": backend, "baseURL": redactedBaseURL, "model": model,
            "apiKey": apiKey.isEmpty ? "" : "<redacted>", "apiKeyHeader": apiKeyHeader,
            "disableThinking": disableThinking, "reasoningEffort": reasoningEffort ?? "-",
            "sendsImages": sendsImages, "extraHeaders": extraHeaders.keys.sorted(),
            "maxTokens": maxTokens, "promptCaching": promptCaching,
        ], displayStyle: .struct)
    }
}

/// A provider choice for Settings: where to connect, how to authenticate and which models to offer.
public struct ModelPreset: Sendable, Equatable, Identifiable {
    public let id: String
    public let title: String
    public let backend: ModelBackend
    public let baseURL: URL
    public let defaultModel: String
    /// Models offered in the picker (names drift: the UI must also accept any typed model name). Empty for
    /// local servers and custom endpoints: list them with `HTTPModelSession.listModels`.
    public let models: [String]
    /// The key is required (false: no key, or an optional one).
    public let needsAPIKey: Bool
    /// Where the user creates an API key.
    public let keyHelpURL: URL?
    /// How the key is sent (Anthropic-compatible presets).
    public let apiKeyHeader: APIKeyHeader
    /// `reasoning_effort` for OpenAI-compatible presets (the lowest the provider accepts); nil = not sent.
    public let reasoningEffort: String?
    /// Models that can't read images: screenshots are replaced by a note (`HTTPModelConfig.sendsImages`).
    public let textOnlyModels: Set<String>
    /// Where to list the provider's models (an OpenAI-format list). nil = derived from the base URL by
    /// `HTTPModelSession.listModels`.
    public let modelsURL: URL?
    /// The user may (and for custom presets must) edit the base URL.
    public let allowsCustomBaseURL: Bool
    /// The server runs on this Mac (no account, no cost).
    public let isLocal: Bool
    /// Extra headers sent with every request (`HTTPModelConfig.extraHeaders`).
    public let extraHeaders: [String: String]
    /// One sentence for Settings: what to do to get this provider working.
    public let setupNote: String

    public init(id: String, title: String, backend: ModelBackend, baseURL: URL, defaultModel: String,
                models: [String], needsAPIKey: Bool, keyHelpURL: URL?, apiKeyHeader: APIKeyHeader? = nil,
                reasoningEffort: String? = nil, textOnlyModels: Set<String> = [], modelsURL: URL? = nil,
                allowsCustomBaseURL: Bool = false, isLocal: Bool = false, extraHeaders: [String: String] = [:],
                setupNote: String = "") {
        self.id = id
        self.title = title
        self.backend = backend
        self.baseURL = baseURL
        self.defaultModel = defaultModel
        self.models = models
        self.needsAPIKey = needsAPIKey
        self.keyHelpURL = keyHelpURL
        self.apiKeyHeader = apiKeyHeader ?? APIKeyHeader.defaultHeader(for: baseURL)
        self.reasoningEffort = reasoningEffort
        self.textOnlyModels = textOnlyModels
        self.modelsURL = modelsURL
        self.allowsCustomBaseURL = allowsCustomBaseURL
        self.isLocal = isLocal
        self.extraHeaders = extraHeaders
        self.setupNote = setupNote
    }

    // MARK: Presets

    public static let minimax = ModelPreset(
        id: "minimax", title: "MiniMax", backend: .anthropicAPI,
        baseURL: URL(string: "https://api.minimax.io/anthropic")!,
        defaultModel: "DeepSeek-Flash", models: ["DeepSeek-Flash", "MiniMax-M3.1-Flash", "MiniMax-M3"],
        needsAPIKey: true, keyHelpURL: URL(string: "https://platform.minimax.io"), apiKeyHeader: .xAPIKey,
        setupNote: "Create an API key on the MiniMax platform and paste it here.")

    public static let deepseek = ModelPreset(
        id: "deepseek", title: "DeepSeek", backend: .anthropicAPI,
        baseURL: URL(string: "https://api.deepseek.com/anthropic")!,
        defaultModel: "deepseek-flash", models: ["deepseek-flash", "deepseek-v4-pro"],
        needsAPIKey: true, keyHelpURL: URL(string: "https://platform.deepseek.com/api_keys"), apiKeyHeader: .xAPIKey,
        textOnlyModels: ["deepseek-flash", "deepseek-v4-pro"],
        modelsURL: URL(string: "https://api.deepseek.com/models"),
        setupNote: "Create an API key on the DeepSeek platform; DeepSeek models read the element list instead of screenshots.")

    public static let kimi = ModelPreset(
        id: "kimi", title: "Kimi (Moonshot)", backend: .anthropicAPI,
        baseURL: URL(string: "https://api.moonshot.ai/anthropic")!,
        defaultModel: "kimi-k2.7-code-highspeed", models: ["kimi-k2.7-code-highspeed", "kimi-k3", "kimi-k2.6"],
        needsAPIKey: true, keyHelpURL: URL(string: "https://platform.moonshot.ai/console/api-keys"), apiKeyHeader: .bearer,
        modelsURL: URL(string: "https://api.moonshot.ai/v1/models"),
        setupNote: "Create a key at platform.moonshot.ai (for a platform.moonshot.cn key, use Other Anthropic-compatible API with https://api.moonshot.cn/anthropic).")

    public static let openrouter = ModelPreset(
        id: "openrouter", title: "OpenRouter", backend: .anthropicAPI,
        baseURL: URL(string: "https://openrouter.ai/api")!,
        defaultModel: "deepseek/deepseek-v4.1-flash",
        models: ["deepseek/deepseek-v4.1-flash", "moonshotai/kimi-k3", "openai/gpt-5.4-mini", "anthropic/claude-haiku-5.5"],
        needsAPIKey: true, keyHelpURL: URL(string: "https://openrouter.ai/settings/keys"), apiKeyHeader: .bearer,
        textOnlyModels: ["deepseek/deepseek-v4.1-flash"],
        modelsURL: URL(string: "https://openrouter.ai/api/v1/models"),
        extraHeaders: ["HTTP-Referer": "https://github.com/kendrekaran/freefall", "X-Title": "\(ComputerIdentity.name)"],
        setupNote: "One OpenRouter key reaches hundreds of models; type any model id from openrouter.ai/models.")

    public static let openai = ModelPreset(
        id: "openai", title: "OpenAI", backend: .openAI,
        baseURL: URL(string: "https://api.openai.com/v1")!,
        defaultModel: "gpt-5.4-mini", models: ["gpt-5.4-mini", "gpt-5.4-nano", "gpt-6.3-astra"],
        needsAPIKey: true, keyHelpURL: URL(string: "https://platform.openai.com/api-keys"), reasoningEffort: "low",
        setupNote: "Create an API key on the OpenAI platform; your account needs billing set up.")

    public static let gemini = ModelPreset(
        id: "gemini", title: "Google Gemini", backend: .openAI,
        baseURL: URL(string: "https://generativelanguage.googleapis.com/v1beta/openai")!,
        defaultModel: "gemini-3.8-flash", models: ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-4-hydrogen"],
        needsAPIKey: true, keyHelpURL: URL(string: "https://aistudio.google.com/apikey"), reasoningEffort: "none",
        setupNote: "Create a free API key in Google AI Studio and paste it here.")

    public static let groq = ModelPreset(
        id: "groq", title: "Groq", backend: .openAI,
        baseURL: URL(string: "https://api.groq.com/openai/v1")!,
        defaultModel: "openai/gpt-oss-120b", models: ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "meta-models/muse-spark-open"],
        needsAPIKey: true, keyHelpURL: URL(string: "https://console.groq.com/keys"), reasoningEffort: "low",
        textOnlyModels: ["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
        setupNote: "Create a free API key in the Groq console; gpt-oss models read the element list instead of screenshots.")

    public static let anthropic = ModelPreset(
        id: "anthropic", title: "Anthropic API", backend: .anthropicAPI,
        baseURL: URL(string: "https://api.anthropic.com")!,
        defaultModel: "claude-haiku-5-5", models: ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"],
        needsAPIKey: true, keyHelpURL: URL(string: "https://platform.claude.com/settings/keys"), apiKeyHeader: .xAPIKey,
        setupNote: "Create an API key in the Claude Console (billed per token, separate from a Claude subscription).")

    public static let ollama = ModelPreset(
        id: "ollama", title: "Ollama (local)", backend: .ollama,
        baseURL: URL(string: "http://localhost:11434")!,
        defaultModel: "qwen3.6:27b-q4_K_M", models: [],
        needsAPIKey: false, keyHelpURL: nil, allowsCustomBaseURL: true, isLocal: true,
        setupNote: "Install Ollama from ollama.com, then pull a model, e.g. ollama pull qwen3.6:27b-q4_K_M.")

    public static let lmstudio = ModelPreset(
        id: "lmstudio", title: "LM Studio (local)", backend: .openAI,
        baseURL: URL(string: "http://localhost:1234/v1")!,
        defaultModel: "", models: [],
        needsAPIKey: false, keyHelpURL: nil, allowsCustomBaseURL: true, isLocal: true,
        setupNote: "In LM Studio, load a model and start the local server (Developer tab); no key needed.")

    /// Any other Anthropic Messages-compatible endpoint: the user enters the base URL and model.
    public static let custom = ModelPreset(
        id: "custom", title: "Other Anthropic-compatible API", backend: .anthropicAPI,
        baseURL: URL(string: "https://api.example.com/anthropic")!,
        defaultModel: "", models: [],
        needsAPIKey: true, keyHelpURL: nil, apiKeyHeader: .both, allowsCustomBaseURL: true,
        setupNote: "Enter the base URL (\(ComputerIdentity.name) adds /v1/messages), the model name and the key.")

    /// Any other OpenAI Chat Completions-compatible endpoint (vLLM, llama.cpp, Together, Mistral, …).
    public static let customOpenAI = ModelPreset(
        id: "custom-openai", title: "Other OpenAI-compatible API", backend: .openAI,
        baseURL: URL(string: "https://api.example.com/v1")!,
        defaultModel: "", models: [],
        needsAPIKey: false, keyHelpURL: nil, allowsCustomBaseURL: true,
        setupNote: "Enter the base URL (\(ComputerIdentity.name) adds /chat/completions), the model name and, if the server needs one, the key.")

    /// OpenCode's free models through the OpenCode app (opencode.ai), which Freefall runs in the background.
    /// The model is an OpenCode model id: "deepseek-v4.1-flash-free" (OpenCode's own provider) or
    /// "<provider>/<model>" for any provider signed in to OpenCode ("github-copilot/gpt-5.4-mini").
    public static let opencode = ModelPreset(
        id: "opencode", title: "OpenCode (free models)", backend: .openCode,
        baseURL: URL(string: "http://127.0.0.1")!,
        defaultModel: "deepseek-v4.1-flash-free",
        models: ["deepseek-v4.1-flash-free", "mimo-v2.6-flash-free", "nemotron-3.5-super-vl-free", "hy4-flash-free"],
        needsAPIKey: false, keyHelpURL: URL(string: "https://opencode.ai/download"),
        textOnlyModels: ["deepseek-v4.1-flash-free", "hy4-flash-free"],
        setupNote: "Install OpenCode from opencode.ai; its free models need no account or key. \(ComputerIdentity.name) runs it in the background. Any model OpenCode can use works too, like github-copilot/<model>.")

    public static let all: [ModelPreset] = [
        .opencode, .minimax, .deepseek, .kimi, .openrouter, .openai, .gemini, .groq, .anthropic, .ollama, .lmstudio, .custom, .customOpenAI,
    ]

    public static func preset(id: String) -> ModelPreset? {
        all.first { $0.id == id }
    }

    /// The preset a saved base URL belongs to (`.custom` / `.customOpenAI` when none matches). Local servers
    /// match by port too (`localhost:1234` is LM Studio).
    public static func preset(for baseURL: URL, backend: ModelBackend) -> ModelPreset {
        if backend == .ollama { return .ollama }
        let fallback: ModelPreset = backend == .openAI ? .customOpenAI : .custom
        let target = endpointKey(baseURL)
        return all.first {
            $0 != .custom && $0 != .customOpenAI && $0.backend == backend && endpointKey($0.baseURL) == target
        } ?? fallback
    }

    /// Host (loopback spellings and trailing dots unified) plus port, for matching base URLs.
    private static func endpointKey(_ url: URL) -> String {
        var host = HTTPModelConfig.normalizedHost(url)
        if HTTPModelConfig.isLoopback(url) { host = "localhost" }
        return "\(host):\(url.port.map(String.init) ?? "")"
    }

    /// True when `model` is one of `textOnlyModels` (case-insensitive).
    public func isTextOnly(model: String) -> Bool {
        let id = model.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        return textOnlyModels.contains { $0.lowercased() == id }
    }

    /// A configuration for this preset: its key header, reasoning effort, extra headers, and images off for
    /// text-only models. `baseURL` overrides the preset's (e.g. a custom endpoint). The key is dropped for
    /// Ollama (it takes none).
    public func makeConfig(model: String? = nil, apiKey: String = "", systemPrompt: String,
                           baseURL: URL? = nil) -> HTTPModelConfig {
        let model = model ?? defaultModel
        return HTTPModelConfig(backend: backend, baseURL: baseURL ?? self.baseURL, model: model,
                               apiKey: backend == .ollama ? "" : apiKey, systemPrompt: systemPrompt,
                               apiKeyHeader: apiKeyHeader,
                               reasoningEffort: ReasoningEffortLadder.start(model: model, configured: reasoningEffort,
                                                                            baseURL: baseURL ?? self.baseURL),
                               sendsImages: !isTextOnly(model: model), extraHeaders: extraHeaders)
    }
}

/// The `reasoning_effort` values to try, lowest first, when a server rejects the one sent: "none", then
/// "minimal", then "low". A rejected "low" (or any value not on the ladder) drops the field instead.
public enum ReasoningEffortLadder {
    static let steps = ["none", "minimal", "low"]

    /// The next value to try after the server rejected `effort`, or nil when the ladder is exhausted.
    public static func next(after effort: String?) -> String? {
        guard let index = position(effort), index + 1 < steps.count else { return nil }
        return steps[index + 1]
    }

    /// The effort to start with: for Gemini's OpenAI-compatible API with "none" configured, the lowest
    /// level the model accepts (Gemini 4 and 3.8+ Flash take "low", other 3.x Flash "minimal", 2.x Flash
    /// "none"), so the first request isn't rejected. Anything else keeps `configured`.
    public static func start(model: String, configured: String?, baseURL: URL) -> String? {
        guard configured?.lowercased() == "none",
              HTTPModelConfig.normalizedHost(baseURL) == "generativelanguage.googleapis.com",
              let (major, minor) = geminiVersion(model) else { return configured }
        let flash = model.lowercased().contains("flash")
        switch major {
        case 4...: return "low"
        case 3 where flash: return minor >= 8 ? "low" : "minimal"
        default: return configured
        }
    }

    /// `remembered` (a value the ladder reached for this model earlier) when it is further down the
    /// ladder than `configured`; otherwise `configured`.
    static func resolved(configured: String?, remembered: String?) -> String? {
        guard let from = position(configured), let to = position(remembered), to > from else { return configured }
        return steps[to]
    }

    private static func position(_ effort: String?) -> Int? {
        guard let effort = effort?.lowercased() else { return nil }
        return steps.firstIndex(of: effort)
    }

    /// The major and minor version in a Gemini model id (`gemini-3.8-flash` → 3, 8; `models/gemini-4-x` → 4, 0).
    private static func geminiVersion(_ model: String) -> (Int, Int)? {
        let id = model.lowercased()
        guard let range = id.range(of: "gemini-") else { return nil }
        let rest = id[range.upperBound...]
        let numbers = rest.prefix { $0.isNumber || $0 == "." }.split(separator: ".", omittingEmptySubsequences: false)
        guard let major = numbers.first.flatMap({ Int($0) }) else { return nil }
        let minor = numbers.count > 1 ? Int(numbers[1]) ?? 0 : 0
        return (major, minor)
    }
}

/// Remembers across launches, per server and model, the `reasoning_effort` the ladder settled on, so the
/// next launch doesn't pay for the rejected requests again. Keyed by the base URL (scheme, host, port and
/// path only, never credentials or a query) and the model; stores nothing else, never the API key.
public struct ReasoningEffortStore {
    private let defaults: UserDefaults?

    /// Backed by `defaults`; nil keeps nothing (each session only remembers in memory).
    public init(defaults: UserDefaults?) {
        self.defaults = defaults
    }

    /// The app's store, in the standard user defaults.
    public static var standard: ReasoningEffortStore { ReasoningEffortStore(defaults: .standard) }
    /// Remembers nothing across sessions.
    public static let inMemoryOnly = ReasoningEffortStore(defaults: nil)

    static let keyPrefix = "httpModel.reasoningEffort."

    /// The defaults key for `config`'s server and model.
    static func key(for config: HTTPModelConfig) -> String {
        var parts = URLComponents()
        parts.scheme = config.baseURL.scheme?.lowercased()
        parts.host = HTTPModelConfig.normalizedHost(config.baseURL)
        parts.port = config.baseURL.port
        parts.path = config.baseURL.path
        let base = parts.string ?? HTTPModelConfig.normalizedHost(config.baseURL)
        return keyPrefix + "\(base)|\(config.model)"
    }

    func effort(for config: HTTPModelConfig) -> String? {
        defaults?.string(forKey: Self.key(for: config))
    }

    func remember(_ effort: String, for config: HTTPModelConfig) {
        defaults?.set(effort, forKey: Self.key(for: config))
    }

    func forget(for config: HTTPModelConfig) {
        defaults?.removeObject(forKey: Self.key(for: config))
    }
}

/// Outcome of `HTTPModelSession.testConnection` (Settings' Test button).
public struct ModelConnectionTest: Sendable, Equatable {
    public var ok: Bool
    /// Request sent → first streamed text.
    public var firstTokenMs: Int?
    /// Request sent → reply finished (or failed).
    public var totalMs: Int?
    /// A short summary for the user, or the same actionable error message a failed turn would show.
    public var message: String

    public init(ok: Bool, firstTokenMs: Int?, totalMs: Int?, message: String) {
        self.ok = ok
        self.firstTokenMs = firstTokenMs
        self.totalMs = totalMs
        self.message = message
    }
}

/// Configuration problems reported by `HTTPModelSession.start()` / `restart(config:)`.
public enum HTTPModelSessionError: Error, LocalizedError, Equatable, Sendable {
    /// The config provider returned nil.
    case notConfigured
    case missingAPIKey(provider: String)
    case missingModel(provider: String)
    case invalidBaseURL(provider: String)
    /// A plain `http://` base URL on the internet while an API key would be sent with every request.
    case insecureBaseURL(provider: String)
    /// `.claudeCode` was passed to the HTTP backend.
    case unsupportedBackend

    public var errorDescription: String? {
        switch self {
        case .notConfigured:
            return "Choose a model provider and add its API key in \(ComputerIdentity.name) settings."
        case let .missingAPIKey(provider):
            return "Add your \(provider) API key in \(ComputerIdentity.name) settings."
        case let .missingModel(provider):
            return "Choose a \(provider) model in \(ComputerIdentity.name) settings."
        case let .invalidBaseURL(provider):
            return "The \(provider) base URL isn't valid. Check it in \(ComputerIdentity.name) settings."
        case let .insecureBaseURL(provider):
            return "The \(provider) base URL uses http://, which would send your API key unencrypted. Use https:// (or remove the key for a server that doesn't need one) in \(ComputerIdentity.name) settings."
        case .unsupportedBackend:
            return "This provider can't be used over HTTP. Choose an API provider (MiniMax, DeepSeek, Kimi, OpenRouter, OpenAI, Gemini, Groq, Anthropic, Ollama, LM Studio or another compatible API) in \(ComputerIdentity.name) settings."
        }
    }
}
