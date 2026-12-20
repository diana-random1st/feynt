import Foundation

/// Why a request failed (internal; turned into a user-facing message by `HTTPModelErrors.message`).
enum HTTPModelFailure: Error, Sendable, Equatable {
    /// The server reported an error: HTTP status (nil when it came inside the stream), the API's error
    /// type (`overloaded_error`, …), its message, and a provider error code (MiniMax `base_resp`).
    case api(status: Int?, type: String?, message: String?, code: Int?)
    /// A `URLError` code: connection refused, timeout, offline…
    case transport(code: Int)
    /// The stream ended before the reply was complete.
    case truncated
    /// The reply finished without any visible text.
    case emptyReply(stopReason: String?)
    case invalidResponse
    /// The request body couldn't be encoded.
    case invalidRequest
    /// The server answered with a redirect to another origin (scheme, host or port), which is never followed:
    /// the request carries the API key and the screen. `host` is where it pointed, if known.
    case redirected(host: String?)

    /// The optional request feature a 4xx response complains about, if `plan` sent it: the thinking setting
    /// (`thinking` / `output_config` / Ollama `think`), `reasoning_effort`, images, or the `max_tokens` field
    /// name. The turn is then retried without it.
    func rejectedFeature(in plan: HTTPModelRequestPlan) -> HTTPModelFeature? {
        guard case let .api(status?, _, message, _) = self else { return nil }
        let lowered = (message ?? "").lowercased()
        let isRequestError = status == 400 || status == 422
        // OpenAI-hosted reasoning models behind another host (Azure, proxies): "Unsupported parameter:
        // 'max_tokens' … Use 'max_completion_tokens' instead."
        if isRequestError, plan.sendsMaxTokensField, lowered.contains("max_completion_tokens") {
            return .maxTokensField
        }
        // Gemini rejects reasoning_effort "none" on thinking-only models without naming it: "Budget 0 is
        // invalid. This model only works in thinking mode."
        // A lower step of the effort ladder may come back as "Unsupported value: 'minimal'", naming only the
        // value. Only "none" and "minimal" are matched that way: a quoted "low" isn't distinctive enough.
        if plan.sendsReasoningField, isRequestError,
           ["reasoning", "think", "budget"].contains(where: { lowered.contains($0) })
            || Self.quotesEffort(plan.config.reasoningEffort, in: lowered) {
            return .reasoningEffort
        }
        if plan.sendsThinkingField, status == 400,
           ["think", "output_config", "effort"].contains(where: { lowered.contains($0) }) {
            return .thinkingSetting
        }
        if plan.sendsImages, plan.messages.contains(where: { !$0.images.isEmpty }) {
            let mentionsImages = ["image", "vision", "multimodal", "multi-modal", "content type"]
                .contains { lowered.contains($0) }
            if mentionsImages, [400, 415, 422].contains(status) { return .images }
            // OpenRouter: "No endpoints found that support image input" (404).
            if status == 404, lowered.contains("image input") { return .images }
            // Text-only models on some OpenAI-compatible servers reject content-part arrays with a schema
            // message that never says "image": "'messages.1.content' : value must be a string" (Groq).
            let newestUserHasImage = plan.messages.last(where: { $0.role == .user })?.images.isEmpty == false
            let wantsString = lowered.contains("must be a string")
                || (lowered.contains("content") && lowered.contains("string"))
            if newestUserHasImage, isRequestError, wantsString { return .images }
        }
        return nil
    }

    /// True when the error says the parameter itself is unknown or unsupported ("Unrecognized request
    /// argument supplied: reasoning_effort", "Unsupported parameter: 'reasoning_effort'"), not just the value
    /// sent. Another value of it would be rejected too, so a rejected `reasoning_effort` is dropped at once
    /// instead of stepping down `ReasoningEffortLadder`.
    var rejectsParameterItself: Bool {
        guard case let .api(_, _, message?, _) = self else { return false }
        let lowered = message.lowercased()
        return ["unrecognized", "unsupported parameter", "unknown parameter", "unknown field", "unknown name",
                "extra inputs are not permitted"].contains { lowered.contains($0) }
    }

    /// True when `message` (lowercased) quotes `effort` and it is "none" or "minimal".
    private static func quotesEffort(_ effort: String?, in message: String) -> Bool {
        guard let effort = effort?.lowercased(), effort == "none" || effort == "minimal" else { return false }
        return message.contains("'\(effort)'") || message.contains("\"\(effort)\"")
    }
}

/// Optional parts of a request that some servers reject. Each one is dropped after a rejection: the turn is
/// retried once without it, and the session remembers that for the model.
enum HTTPModelFeature: String, Sendable, Hashable, CaseIterable {
    /// Anthropic `thinking` / `output_config`, Ollama `think: false`.
    case thinkingSetting
    /// OpenAI-compatible `reasoning_effort`.
    case reasoningEffort
    /// Screenshots (replaced by `HTTPModelHistory.imageUnsupportedNote`).
    case images
    /// The `max_tokens` field name (OpenAI-compatible APIs): `max_completion_tokens` is sent instead.
    case maxTokensField
}

enum HTTPModelErrors {

    // MARK: Parsing error bodies

    /// A failure for a non-2xx response.
    static func failure(status: Int, body: String) -> HTTPModelFailure {
        if let object = jsonObject(body) ?? firstJSONObjectInArray(body), let failure = failure(json: object, status: status) {
            return failure
        }
        let trimmed = body.trimmingCharacters(in: .whitespacesAndNewlines)
        return .api(status: status, type: nil, message: trimmed.isEmpty ? nil : trimmed, code: nil)
    }

    /// Gemini wraps its error bodies in an array: `[{"error":{…}}]`.
    static func firstJSONObjectInArray(_ text: String) -> [String: Any]? {
        guard let data = text.data(using: .utf8),
              let array = (try? JSONSerialization.jsonObject(with: data)) as? [Any] else { return nil }
        return array.first as? [String: Any]
    }

    /// The error inside a JSON body, if it holds one. Understands Anthropic (`{"type":"error","error":
    /// {"type","message"}}`), OpenAI (`{"error":{"message","type","code"}}`, `code` a string), Gemini and
    /// OpenRouter (`{"error":{"code":401,"message","status"}}`), Ollama (`{"error":"…"}`), MiniMax
    /// (`{"base_resp":{"status_code","status_msg"}}`) and generic `{"message"}` / `{"detail"}` shapes.
    static func failure(json object: [String: Any], status: Int?) -> HTTPModelFailure? {
        if let error = object["error"] as? [String: Any] {
            return .api(status: status, type: errorType(error),
                        message: error["message"] as? String ?? object["message"] as? String,
                        code: jsonInt(error["code"]))
        }
        if let error = object["error"] as? String {
            return .api(status: status, type: object["type"] as? String == "error" ? nil : object["type"] as? String,
                        message: error, code: nil)
        }
        if let base = object["base_resp"] as? [String: Any], let code = jsonInt(base["status_code"]), code != 0 {
            return .api(status: status, type: nil, message: base["status_msg"] as? String, code: code)
        }
        if object["type"] as? String == "error" {
            return .api(status: status, type: nil, message: object["message"] as? String, code: nil)
        }
        if let status, status >= 400 {
            let message = object["message"] as? String ?? object["detail"] as? String
            return .api(status: status, type: nil, message: message, code: nil)
        }
        return nil
    }

    /// The most specific error type in an error object: OpenAI's string `code` when it is more precise than
    /// the generic `invalid_request_error`, else `type`, else Gemini's `status` (`UNAUTHENTICATED`, …).
    private static func errorType(_ error: [String: Any]) -> String? {
        let type = (error["type"] as? String).flatMap { $0.isEmpty ? nil : $0 }
        let code = (error["code"] as? String).flatMap { $0.isEmpty ? nil : $0 }
        if let code, type == nil || type == "invalid_request_error" || type == "error" {
            if specificErrorCodes.contains(code) || type == nil { return code }
        }
        return type ?? (error["status"] as? String)
    }

    private static let specificErrorCodes: Set<String> = [
        "invalid_api_key", "model_not_found", "insufficient_quota", "rate_limit_exceeded", "context_length_exceeded",
    ]

    /// True when a server message says the API key is wrong (Gemini answers a bad key with HTTP 400).
    static func messageSaysKeyIsInvalid(_ message: String?) -> Bool {
        let lowered = (message ?? "").lowercased()
        guard lowered.contains("api key") || lowered.contains("api_key") || lowered.contains("apikey") else { return false }
        return ["invalid", "not valid", "incorrect", "expired", "missing", "no auth", "revoked",
                // Google: "Please pass a valid API key" (as HTTP 400).
                "pass a valid", "provide a valid", "requires a valid"].contains { lowered.contains($0) }
    }

    // MARK: User-facing messages

    /// A specific, actionable message for the user. Never contains the API key.
    static func message(for error: Error, config: HTTPModelConfig) -> String {
        if let error = error as? HTTPModelSessionError { return error.errorDescription ?? "Check \(ComputerIdentity.name) settings." }
        if let error = error as? URLError { return transportMessage(code: error.code.rawValue, config: config) }
        guard let failure = error as? HTTPModelFailure else {
            let detail = sanitizedDetail(error.localizedDescription, secret: config.apiKey)
            return "\(config.providerName) failed." + (detail.map { " Details: \($0)" } ?? "")
        }
        let provider = config.providerName
        switch failure {
        case let .api(status, type, message, code):
            return apiMessage(status: status, type: type, message: message, code: code, config: config)
        case let .transport(code):
            return transportMessage(code: code, config: config)
        case .truncated:
            return "\(provider) closed the connection before the reply finished. Try again."
        case let .emptyReply(stopReason):
            switch stopReason {
            case "max_tokens", "length":
                return "\(config.model) used up its \(config.maxTokens) output tokens without replying. Try again."
            case "refusal":
                return "\(provider) declined to answer this request."
            default:
                return "\(config.model) returned an empty reply. Try again."
            }
        case .invalidResponse:
            return "\(provider) sent a reply \(ComputerIdentity.name) couldn't read. Check the base URL in \(ComputerIdentity.name) settings."
        case .invalidRequest:
            return "\(ComputerIdentity.name) couldn't build the request for \(provider). Check the model settings in \(ComputerIdentity.name) settings."
        case let .redirected(host):
            let target = host.map { " (\($0))" } ?? ""
            return "\(provider) redirected the request to another server\(target). \(ComputerIdentity.name) doesn't follow that, so your API key and screen stay private. Check the base URL in \(ComputerIdentity.name) settings."
        }
    }

    /// A message for a failed model-list request (`HTTPModelSession.listModels`).
    static func listingMessage(status: Int, body: String, url: URL?, config: HTTPModelConfig) -> String {
        let provider = config.providerName
        if status == 404 {
            let path = url?.path ?? ""
            return "\(provider) doesn't offer a model list at \(path.isEmpty ? config.hostDescription : path) (404). Type the model name instead."
        }
        if status == 401 || status == 403, config.trimmedAPIKey.isEmpty {
            return HTTPModelSessionError.missingAPIKey(provider: provider).errorDescription ?? "Add your API key in \(ComputerIdentity.name) settings."
        }
        let failure = failure(status: status, body: body)
        if config.backend == .ollama {
            return "Ollama couldn't list its models (HTTP \(status)). Check the Ollama URL in \(ComputerIdentity.name) settings."
        }
        return message(for: failure, config: config)
    }

    private static func apiMessage(status: Int?, type: String?, message: String?, code: Int?,
                                   config: HTTPModelConfig) -> String {
        let provider = config.providerName
        let model = config.model
        let detail = sanitizedDetail(message, secret: config.apiKey)
        let details = detail.map { " Details: \($0)" } ?? ""

        if config.backend == .ollama {
            let lowered = (message ?? "").lowercased()
            if lowered.contains("page not found") {
                return "The server at \(config.hostDescription) doesn't look like Ollama (no /api/chat). Check the Ollama URL in \(ComputerIdentity.name) settings."
            }
            if status == 404 || (lowered.contains("not found") && lowered.contains("model")) {
                return "Ollama doesn't have \(model). Run: ollama pull \(model)"
            }
            if status == 401 || status == 403 {
                return "Ollama needs you to sign in to use \(model). Run: ollama signin"
            }
            if lowered.contains("does not support") && lowered.contains("image") {
                return "\(model) can't read screenshots. Pick a vision model, or set screenshots to Never in \(ComputerIdentity.name) settings."
            }
            return "Ollama couldn't run \(model)." + details
        }

        var effective = effectiveStatus(status: status, type: type, code: code)
        if effective == 400 || effective == nil, messageSaysKeyIsInvalid(message) { effective = 401 }
        switch effective {
        case 401:
            return "\(provider) rejected the API key (invalid api key). Check it in \(ComputerIdentity.name) settings."
        case 403:
            return "\(provider) rejected the API key (invalid api key), or it isn't allowed to use \(model). Check it in \(ComputerIdentity.name) settings."
        case 402:
            return "\(provider) says the account can't pay for \(model) (402). Top up or check your plan, then try again." + details
        case 404:
            return "\(provider) couldn't find the model \"\(model)\" (404). Check the model name and base URL in \(ComputerIdentity.name) settings." + details
        case 413:
            return "The request was too large for \(provider) (413). Start a new conversation, or use fewer screenshots." + details
        case 429:
            return "\(provider) is rate limiting requests (429). Wait a moment, then try again." + details
        case 529:
            return "\(provider) is overloaded right now. Try again in a moment."
        case 503:
            return "\(provider) is temporarily unavailable (503). Try again in a moment."
        case 504:
            return "\(provider) took too long to answer (504). Try again."
        case let .some(code) where (500...599).contains(code):
            return "\(provider) had a server error (HTTP \(code)). Try again in a moment." + details
        case 400:
            return "\(provider) rejected the request (400)." + details
        case let .some(code):
            return "\(provider) returned an error (HTTP \(code))." + details
        case nil:
            return "\(provider) reported an error." + details
        }
    }

    /// The HTTP status that best describes an error, using the error type for in-stream errors.
    static func effectiveStatus(status: Int?, type: String?, code: Int?) -> Int? {
        if type == "overloaded_error" { return 529 }
        if status == 401 || status == 403 { return status }
        switch type {
        case "authentication_error": return 401
        case "permission_error": return 403
        case "billing_error": return 402
        case "not_found_error": return 404
        case "request_too_large": return 413
        case "rate_limit_error": return 429
        case "timeout_error": return 504
        case "api_error": return status ?? 500
        case "invalid_request_error": return status ?? 400
        // OpenAI string codes and Gemini statuses.
        case "invalid_api_key", "UNAUTHENTICATED": return 401
        case "PERMISSION_DENIED": return 403
        case "insufficient_quota": return 402
        case "model_not_found", "NOT_FOUND": return status ?? 404
        case "rate_limit_exceeded", "RESOURCE_EXHAUSTED": return 429
        case "UNAVAILABLE": return status ?? 503
        case "DEADLINE_EXCEEDED": return status ?? 504
        case "INTERNAL": return status ?? 500
        case "INVALID_ARGUMENT", "FAILED_PRECONDITION", "context_length_exceeded": return status ?? 400
        default: break
        }
        // MiniMax `base_resp.status_code` values (best effort).
        switch code {
        case 1004, 2049: return 401
        case 1008: return 402
        case 1002, 1039: return 429
        case 1000, 1001, 1013: return status ?? 500
        case 2013: return status ?? 400
        // OpenRouter and Gemini put the HTTP status in `code` (that's all an in-stream error carries).
        case let .some(code) where status == nil && (400...599).contains(code): return code
        default: return status
        }
    }

    static func transportMessage(code rawCode: Int, config: HTTPModelConfig) -> String {
        let provider = config.providerName
        let host = config.hostDescription
        let seconds = Int(config.requestTimeout.rounded())
        let ollama = config.backend == .ollama
        let code = URLError.Code(rawValue: rawCode)
        switch code {
        case .cannotConnectToHost where ollama && config.isLoopbackHost,
             .cannotFindHost where ollama && config.isLoopbackHost:
            return "Ollama isn't running. Open the Ollama app or run: ollama serve"
        case .cannotConnectToHost where config.backend == .openAI && config.isLoopbackHost:
            return "Couldn't connect to \(provider) at \(host). Start its local server (in LM Studio: Developer tab, Start Server) and check the base URL in \(ComputerIdentity.name) settings."
        case .cannotConnectToHost:
            return ollama
                ? "Couldn't connect to Ollama at \(host). Check that it's running and the URL in \(ComputerIdentity.name) settings."
                : "Couldn't connect to \(host). Check your internet connection and the base URL in \(ComputerIdentity.name) settings."
        case .timedOut:
            return ollama
                ? "Ollama didn't respond within \(seconds) s. The model may still be loading; try again in a moment."
                : "\(provider) didn't respond within \(seconds) s. Check your internet connection and try again."
        case .notConnectedToInternet, .dataNotAllowed, .internationalRoamingOff:
            return "You're offline. Check your internet connection and try again."
        case .cannotFindHost, .dnsLookupFailed:
            return "Couldn't find \(host). Check your internet connection and the base URL in \(ComputerIdentity.name) settings."
        case .networkConnectionLost:
            return "The connection to \(provider) was lost. Try again."
        case .secureConnectionFailed, .serverCertificateUntrusted, .serverCertificateHasBadDate,
             .serverCertificateNotYetValid, .serverCertificateHasUnknownRoot, .clientCertificateRejected,
             .clientCertificateRequired:
            return "Couldn't make a secure connection to \(host). Check the base URL in \(ComputerIdentity.name) settings."
        case .appTransportSecurityRequiresSecureConnection:
            return "\(host) needs an https:// base URL. Fix it in \(ComputerIdentity.name) settings."
        case .badURL, .unsupportedURL:
            return "The \(provider) base URL isn't valid. Check it in \(ComputerIdentity.name) settings."
        case .cancelled:
            return "The request to \(provider) was cancelled."
        default:
            return "Couldn't reach \(provider): \(URLError(code).localizedDescription)"
        }
    }

    // MARK: Secrets

    /// A short, single-line excerpt of a server message that is safe to show: HTML pages are dropped, the
    /// API key is redacted, and if the text still echoes part of the key the detail is dropped entirely.
    static func sanitizedDetail(_ message: String?, secret: String, limit: Int = 240) -> String? {
        guard let raw = message?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else { return nil }
        let lowered = raw.lowercased()
        if lowered.hasPrefix("<!doctype") || lowered.contains("<html") { return nil }
        let collapsed = raw.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
        guard var safe = redacted(collapsed, secret: secret) else { return nil }
        if safe.count > limit { safe = String(safe.prefix(limit - 1)) + "…" }
        return safe
    }

    /// `text` with the secret replaced, or nil if 10+ consecutive characters of it remain (a partial echo).
    static func redacted(_ text: String, secret: String) -> String? {
        let key = secret.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty else { return text }
        let output = text.replacingOccurrences(of: key, with: "[redacted]")
        let window = 10
        let characters = Array(key)
        if characters.count >= window {
            for start in 0...(characters.count - window)
            where output.contains(String(characters[start..<(start + window)])) {
                return nil
            }
        }
        return output
    }
}
