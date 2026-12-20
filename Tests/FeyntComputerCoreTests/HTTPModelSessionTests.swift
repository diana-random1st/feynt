import CoreGraphics
import XCTest
@testable import FeyntComputerCore

// MARK: - Stub HTTP server (URLProtocol, no network)

/// A latch a stubbed response can wait on mid-stream.
final class StubGate: @unchecked Sendable {
    private let condition = NSCondition()
    private var isOpen = false

    func open() {
        condition.lock()
        isOpen = true
        condition.broadcast()
        condition.unlock()
    }

    /// Blocks until opened (true) or until `shouldStop` returns true (false).
    func wait(shouldStop: () -> Bool) -> Bool {
        condition.lock()
        defer { condition.unlock() }
        while !isOpen {
            if shouldStop() { return false }
            _ = condition.wait(until: Date().addingTimeInterval(0.005))
        }
        return true
    }
}

struct StubResponse: Sendable {
    enum Step: Sendable {
        case data(Data)
        case wait(StubGate)
        case pause(TimeInterval)
        case fail(URLError.Code)
    }

    /// Fail before any response (connection refused, timeout…).
    var connectError: URLError.Code?
    var status = 200
    var headers: [String: String] = ["Content-Type": "text/event-stream; charset=utf-8"]
    var steps: [Step] = []
    /// Answer with `status` (a 3xx) redirecting here; the new request carries every header and the body
    /// (what URLSession does for a 307), and goes to the same stub server.
    var redirectTo: URL?

    static func redirect(_ status: Int = 307, to url: String) -> StubResponse {
        StubResponse(status: status, headers: ["Location": url], redirectTo: URL(string: url))
    }

    static func sse(_ body: String, chunkSize: Int? = nil) -> StubResponse {
        StubResponse(steps: chunks(Data(body.utf8), size: chunkSize).map { .data($0) })
    }

    /// Sends `first`, waits for `gate`, then sends `rest`.
    static func sse(_ first: String, then gate: StubGate, _ rest: String) -> StubResponse {
        StubResponse(steps: [.data(Data(first.utf8)), .wait(gate), .data(Data(rest.utf8))])
    }

    static func ndjson(_ body: String, chunkSize: Int? = nil) -> StubResponse {
        StubResponse(headers: ["Content-Type": "application/x-ndjson"],
                     steps: chunks(Data(body.utf8), size: chunkSize).map { .data($0) })
    }

    static func json(status: Int, _ body: String) -> StubResponse {
        StubResponse(status: status, headers: ["Content-Type": "application/json"], steps: [.data(Data(body.utf8))])
    }

    static func failure(_ code: URLError.Code) -> StubResponse {
        StubResponse(connectError: code)
    }

    static func chunks(_ data: Data, size: Int?) -> [Data] {
        guard let size, size > 0 else { return [data] }
        return stride(from: 0, to: data.count, by: size).map { data.subdata(in: $0..<min($0 + size, data.count)) }
    }
}

struct RecordedRequest: @unchecked Sendable {
    var method: String
    var url: URL
    var headers: [String: String]
    var body: Data

    init(_ request: URLRequest) {
        method = request.httpMethod ?? "GET"
        url = request.url!
        headers = request.allHTTPHeaderFields ?? [:]
        if let body = request.httpBody {
            self.body = body
        } else if let stream = request.httpBodyStream {
            var data = Data()
            stream.open()
            var buffer = [UInt8](repeating: 0, count: 64 * 1024)
            while stream.hasBytesAvailable {
                let n = stream.read(&buffer, maxLength: buffer.count)
                if n <= 0 { break }
                data.append(buffer, count: n)
            }
            stream.close()
            body = data
        } else {
            body = Data()
        }
    }

    var path: String { url.path }
    var json: [String: Any] { ((try? JSONSerialization.jsonObject(with: body)) as? [String: Any]) ?? [:] }
    var messages: [[String: Any]] { json["messages"] as? [[String: Any]] ?? [] }
    var bodyText: String { String(decoding: body, as: UTF8.self) }

    func header(_ name: String) -> String? {
        headers.first { $0.key.lowercased() == name.lowercased() }?.value
    }
}

/// Answers requests for the URLSessions it made. Chat requests (`/v1/messages`, `/api/chat`,
/// `/chat/completions`) get the queued responses in order; `HEAD`, `/api/generate` and `/api/tags` have
/// defaults; other `GET`s answer what `setGET` registered for their path.
final class StubServer: @unchecked Sendable {
    let id = UUID().uuidString
    private let lock = NSLock()
    private var recorded: [RecordedRequest] = []
    private var chatQueue: [StubResponse] = []
    private var tags = #"{"models":[]}"#
    private var getResponses: [String: StubResponse] = [:]
    /// Answers every request (overrides routing), e.g. "nothing is listening".
    private var everything: StubResponse?

    private final class Registry: @unchecked Sendable {
        let lock = NSLock()
        var servers: [String: StubServer] = [:]
    }

    private static let registry = Registry()

    func makeURLSession() -> URLSession {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [StubURLProtocol.self]
        configuration.httpAdditionalHeaders = ["X-Stub-Server": id]
        Self.registry.lock.lock()
        Self.registry.servers[id] = self
        Self.registry.lock.unlock()
        return URLSession(configuration: configuration)
    }

    func unregister() {
        Self.registry.lock.lock()
        Self.registry.servers[id] = nil
        Self.registry.lock.unlock()
    }

    static func server(for request: URLRequest) -> StubServer? {
        registry.lock.lock()
        defer { registry.lock.unlock() }
        guard let id = request.value(forHTTPHeaderField: "X-Stub-Server") else { return nil }
        return registry.servers[id]
    }

    func enqueueChat(_ responses: StubResponse...) {
        lock.lock()
        chatQueue += responses
        lock.unlock()
    }

    func answerEverything(with response: StubResponse) {
        lock.lock()
        everything = response
        lock.unlock()
    }

    /// The answer to `GET <path>` (e.g. `/v1/models`).
    func setGET(_ path: String, _ response: StubResponse) {
        lock.lock()
        getResponses[path] = response
        lock.unlock()
    }

    func setTags(_ json: String) {
        lock.lock()
        tags = json
        lock.unlock()
    }

    var requests: [RecordedRequest] {
        lock.lock()
        defer { lock.unlock() }
        return recorded
    }

    var chatRequests: [RecordedRequest] {
        requests.filter { $0.method == "POST" && Self.isChatPath($0.path) }
    }

    static func isChatPath(_ path: String) -> Bool {
        path.hasSuffix("/v1/messages") || path.hasSuffix("/api/chat") || path.hasSuffix("/chat/completions")
    }

    func record(_ request: RecordedRequest) -> StubResponse {
        lock.lock()
        defer { lock.unlock() }
        recorded.append(request)
        if let everything { return everything }
        if request.method == "HEAD" { return StubResponse(status: 405, headers: [:]) }
        if request.path.hasSuffix("/api/generate") {
            return .json(status: 200, #"{"model":"m","response":"","done":true,"done_reason":"load"}"#)
        }
        if request.method == "GET", let response = getResponses[request.path] { return response }
        if request.path.hasSuffix("/api/tags") { return .json(status: 200, tags) }
        if request.method == "POST", Self.isChatPath(request.path) {
            if !chatQueue.isEmpty { return chatQueue.removeFirst() }
            if request.path.hasSuffix("/api/chat") { return .ndjson(NDJSON.reply(["done"])) }
            if request.path.hasSuffix("/chat/completions") { return .sse(OAI.reply(["done"])) }
            return .sse(SSE.reply(["done"]))
        }
        return .json(status: 404, #"{"error":"not found"}"#)
    }
}

final class StubURLProtocol: URLProtocol, @unchecked Sendable {
    private let stateLock = NSLock()
    private var stopped = false

    private var isStopped: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return stopped
    }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let server = StubServer.server(for: request) else {
            client?.urlProtocol(self, didFailWithError: URLError(.cannotConnectToHost))
            return
        }
        let response = server.record(RecordedRequest(request))
        DispatchQueue.global(qos: .userInitiated).async { self.play(response) }
    }

    override func stopLoading() {
        stateLock.lock()
        stopped = true
        stateLock.unlock()
    }

    private func play(_ response: StubResponse) {
        guard !isStopped else { return }
        if let code = response.connectError {
            client?.urlProtocol(self, didFailWithError: URLError(code))
            return
        }
        let http = HTTPURLResponse(url: request.url!, statusCode: response.status, httpVersion: "HTTP/1.1",
                                   headerFields: response.headers)!
        if let target = response.redirectTo {
            var next = request
            next.url = target
            client?.urlProtocol(self, wasRedirectedTo: next, redirectResponse: http)
            if isStopped { return } // Followed: a new load starts for `next`.
        }
        client?.urlProtocol(self, didReceive: http, cacheStoragePolicy: .notAllowed)
        for step in response.steps {
            if isStopped { return }
            switch step {
            case let .data(data):
                client?.urlProtocol(self, didLoad: data)
            case let .wait(gate):
                guard gate.wait(shouldStop: { self.isStopped }) else { return }
            case let .pause(seconds):
                Thread.sleep(forTimeInterval: seconds)
            case let .fail(code):
                client?.urlProtocol(self, didFailWithError: URLError(code))
                return
            }
        }
        if !isStopped { client?.urlProtocolDidFinishLoading(self) }
    }
}

// MARK: - Stream builders

enum SSE {
    static func json(_ object: Any) -> String {
        String(decoding: try! JSONSerialization.data(withJSONObject: object, options: [.sortedKeys, .fragmentsAllowed]),
               as: UTF8.self)
    }

    static func event(_ name: String, _ object: [String: Any]) -> String {
        "event: \(name)\ndata: \(json(object))\n\n"
    }

    static func start(input: Int = 120, cacheRead: Int = 0) -> String {
        event("message_start", ["type": "message_start",
                                "message": ["id": "msg_1", "type": "message", "role": "assistant", "content": [],
                                            "model": "DeepSeek-Flash",
                                            "usage": ["input_tokens": input, "cache_read_input_tokens": cacheRead,
                                                      "output_tokens": 1]]])
    }

    static func textBlockStart(_ index: Int = 0) -> String {
        event("content_block_start", ["type": "content_block_start", "index": index,
                                      "content_block": ["type": "text", "text": ""]])
    }

    static func text(_ text: String, index: Int = 0) -> String {
        event("content_block_delta", ["type": "content_block_delta", "index": index,
                                      "delta": ["type": "text_delta", "text": text]])
    }

    static func blockStop(_ index: Int = 0) -> String {
        event("content_block_stop", ["type": "content_block_stop", "index": index])
    }

    /// A complete thinking block at `index`.
    static func thinking(_ text: String, index: Int = 0) -> String {
        event("content_block_start", ["type": "content_block_start", "index": index,
                                      "content_block": ["type": "thinking", "thinking": ""]])
            + event("content_block_delta", ["type": "content_block_delta", "index": index,
                                            "delta": ["type": "thinking_delta", "thinking": text]])
            + event("content_block_delta", ["type": "content_block_delta", "index": index,
                                            "delta": ["type": "signature_delta", "signature": "c2ln"]])
            + blockStop(index)
    }

    static let ping = "event: ping\ndata: {\"type\": \"ping\"}\n\n"

    static func end(output: Int = 9, stopReason: String = "end_turn") -> String {
        event("message_delta", ["type": "message_delta", "delta": ["stop_reason": stopReason, "stop_sequence": NSNull()],
                                "usage": ["output_tokens": output]])
            + event("message_stop", ["type": "message_stop"])
    }

    static func error(_ type: String, _ message: String) -> String {
        event("error", ["type": "error", "error": ["type": type, "message": message]])
    }

    static func reply(_ texts: [String], thinking: [String] = [], input: Int = 120, output: Int = 9,
                      cacheRead: Int = 0) -> String {
        var body = start(input: input, cacheRead: cacheRead) + ping
        var index = 0
        for t in thinking {
            body += Self.thinking(t, index: index)
            index += 1
        }
        body += textBlockStart(index)
        for t in texts { body += text(t, index: index) }
        body += blockStop(index) + end(output: output)
        return body
    }
}

enum NDJSON {
    static func chunk(_ text: String, thinking: String? = nil) -> String {
        var message: [String: Any] = ["role": "assistant", "content": text]
        if let thinking { message["thinking"] = thinking }
        return SSE.json(["model": "qwen3.6:27b-q4_K_M", "created_at": "2026-12-15T12:00:00Z",
                         "message": message, "done": false]) + "\n"
    }

    static func done(prompt: Int = 200, eval: Int = 12, reason: String = "stop") -> String {
        SSE.json(["model": "qwen3.6:27b-q4_K_M", "message": ["role": "assistant", "content": ""], "done": true,
                  "done_reason": reason, "prompt_eval_count": prompt, "eval_count": eval,
                  "total_duration": 123_456_789]) + "\n"
    }

    static func reply(_ texts: [String]) -> String {
        texts.map { chunk($0) }.joined() + done()
    }
}

/// Deterministic RNG for chunk-boundary fuzzing.
struct SplitMix64: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

// MARK: - Parsing (pure)

final class HTTPModelStreamParsingTests: XCTestCase {

    private func decodeSSE(_ chunks: [Data]) throws -> [HTTPStreamEvent] {
        var splitter = HTTPLineSplitter()
        var parser = SSEParser()
        var events: [HTTPStreamEvent] = []
        for chunk in chunks {
            for line in splitter.push(contentsOf: chunk) {
                if let message = parser.feed(line: line) { events += try AnthropicStreamDecoder.decode(message) }
            }
        }
        if let line = splitter.finish(), let message = parser.feed(line: line) {
            events += try AnthropicStreamDecoder.decode(message)
        }
        if let message = parser.finish() { events += try AnthropicStreamDecoder.decode(message) }
        return events
    }

    private func texts(_ events: [HTTPStreamEvent]) -> String {
        events.compactMap { if case let .text(t) = $0 { return t } else { return nil } }.joined()
    }

    func testSSEAcrossArbitraryChunkBoundaries() throws {
        let body = SSE.start(input: 321, cacheRead: 300) + ": keep-alive\n\n" + SSE.ping + SSE.thinking("secret plan")
            + SSE.textBlockStart(1) + SSE.text("click #3\n", index: 1) + SSE.text("type \"café ✓ 日本🙂\"\n", index: 1)
            + SSE.text("done", index: 1) + SSE.blockStop(1) + SSE.end(output: 17)
        let expected = try decodeSSE([Data(body.utf8)])
        XCTAssertEqual(texts(expected), "click #3\ntype \"café ✓ 日本🙂\"\ndone")
        XCTAssertEqual(expected.first, .started)
        XCTAssertEqual(expected.last, .finished)
        XCTAssertTrue(expected.contains(.usage(HTTPUsage(input: 321, output: 1, cacheRead: 300))))
        XCTAssertTrue(expected.contains(.usage(HTTPUsage(output: 17))))
        XCTAssertTrue(expected.contains(.stopReason("end_turn")))
        XCTAssertFalse(texts(expected).contains("secret"), "thinking is never surfaced")

        let crlf = body.replacingOccurrences(of: "\n", with: "\r\n")
        for variant in [body, crlf] {
            let data = Data(variant.utf8)
            var rng = SplitMix64(state: 42)
            for _ in 0..<60 {
                var chunks: [Data] = []
                var offset = 0
                while offset < data.count {
                    let size = Int.random(in: 1...19, using: &rng)
                    chunks.append(data.subdata(in: offset..<min(offset + size, data.count)))
                    offset += size
                }
                XCTAssertEqual(try decodeSSE(chunks), expected)
            }
            // One byte at a time (splits every multi-byte character).
            XCTAssertEqual(try decodeSSE(data.map { Data([$0]) }), expected)
        }
    }

    func testSSEFieldRules() {
        var parser = SSEParser()
        XCTAssertNil(parser.feed(line: ": comment"))
        XCTAssertNil(parser.feed(line: "event: a"))
        XCTAssertNil(parser.feed(line: "data:one"))
        XCTAssertNil(parser.feed(line: "data: two"))
        XCTAssertNil(parser.feed(line: "id: 7"))
        XCTAssertNil(parser.feed(line: "retry: 100"))
        XCTAssertEqual(parser.feed(line: ""), SSEParser.Message(event: "a", data: "one\ntwo"))
        XCTAssertNil(parser.feed(line: ""), "a blank line with nothing pending dispatches nothing")
        XCTAssertNil(parser.feed(line: "data: x"))
        XCTAssertEqual(parser.feed(line: "event: b"), SSEParser.Message(event: nil, data: "x"),
                       "a missing separator line doesn't merge two events")
        XCTAssertNil(parser.feed(line: "data: y"))
        XCTAssertEqual(parser.finish(), SSEParser.Message(event: "b", data: "y"), "a final event without a blank line is flushed")
        XCTAssertNil(parser.finish())

        var splitter = HTTPLineSplitter()
        XCTAssertEqual(splitter.push(contentsOf: Data("a\r\n\nb".utf8)), ["a", ""])
        XCTAssertEqual(splitter.finish(), "b")
        XCTAssertNil(splitter.finish())
    }

    func testAnthropicDecoderIgnoresNonTextDeltasAndThrowsOnErrorEvents() throws {
        func decode(_ json: String, event: String? = nil) throws -> [HTTPStreamEvent] {
            try AnthropicStreamDecoder.decode(SSEParser.Message(event: event, data: json))
        }
        XCTAssertEqual(try decode(#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"hmm"}}"#), [])
        XCTAssertEqual(try decode(#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"x"}}"#), [])
        XCTAssertEqual(try decode(#"{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{"}}"#), [])
        XCTAssertEqual(try decode(#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}"#), [])
        XCTAssertEqual(try decode(#"{"type":"ping"}"#), [])
        XCTAssertEqual(try decode("[DONE]"), [])
        XCTAssertEqual(try decode(#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}"#), [.text("hi")])
        XCTAssertThrowsError(try decode(#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#)) {
            XCTAssertEqual($0 as? HTTPModelFailure, .api(status: nil, type: "overloaded_error", message: "Overloaded", code: nil))
        }
        // The event name is used when the JSON has no type.
        XCTAssertThrowsError(try decode(#"{"error":{"type":"api_error","message":"boom"}}"#, event: "error"))
    }

    func testOllamaDecoder() throws {
        XCTAssertEqual(try OllamaStreamDecoder.decode(line: NDJSON.chunk("", thinking: "let me think")), [])
        XCTAssertEqual(try OllamaStreamDecoder.decode(line: NDJSON.chunk("click #1\n")), [.text("click #1\n")])
        XCTAssertEqual(try OllamaStreamDecoder.decode(line: NDJSON.done(prompt: 50, eval: 5, reason: "stop")),
                       [.usage(HTTPUsage(input: 50, output: 5)), .stopReason("stop"), .finished])
        XCTAssertEqual(try OllamaStreamDecoder.decode(line: "   "), [])
        XCTAssertThrowsError(try OllamaStreamDecoder.decode(line: #"{"error":"model 'x' not found"}"#)) {
            XCTAssertEqual($0 as? HTTPModelFailure, .api(status: nil, type: nil, message: "model 'x' not found", code: nil))
        }
    }
}

// MARK: - Pure configuration, history and error-message tests

final class HTTPModelConfigAndHistoryTests: XCTestCase {
    private let key = "mm-test-KEY-0123456789abcdef" // gitleaks:allow (upstream test fixture, not a key)

    func testPresets() {
        XCTAssertEqual(ModelPreset.minimax.title, "MiniMax")
        XCTAssertEqual(ModelPreset.minimax.baseURL.absoluteString, "https://api.minimax.io/anthropic")
        XCTAssertEqual(ModelPreset.minimax.models, ["DeepSeek-Flash", "MiniMax-M3.1-Flash", "MiniMax-M3"])
        XCTAssertEqual(ModelPreset.minimax.defaultModel, "DeepSeek-Flash")
        XCTAssertEqual(ModelPreset.anthropic.defaultModel, "claude-haiku-5-5")
        XCTAssertEqual(ModelPreset.anthropic.models, ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"])
        XCTAssertEqual(ModelPreset.ollama.backend, .ollama)
        XCTAssertEqual(ModelPreset.ollama.models, [])
        XCTAssertFalse(ModelPreset.ollama.needsAPIKey)
        XCTAssertEqual(ModelPreset.ollama.defaultModel, "qwen3.6:27b-q4_K_M")
        XCTAssertEqual(ModelPreset.custom.title, "Other Anthropic-compatible API")
        XCTAssertEqual(ModelPreset.all.map(\.id), ["opencode", "minimax", "deepseek", "kimi", "openrouter", "openai", "gemini", "groq",
                                                   "anthropic", "ollama", "lmstudio", "custom", "custom-openai"])
        XCTAssertEqual(ModelPreset.preset(for: URL(string: "https://api.minimax.io/anthropic/")!, backend: .anthropicAPI), .minimax)
        XCTAssertEqual(ModelPreset.preset(for: URL(string: "https://gateway.example.org")!, backend: .anthropicAPI), .custom)
        XCTAssertEqual(ModelBackend.allCases, [.claudeCode, .anthropicAPI, .ollama, .openAI, .openCode])

        let config = ModelPreset.minimax.makeConfig(apiKey: key, systemPrompt: "S")
        XCTAssertEqual(config.model, "DeepSeek-Flash")
        XCTAssertTrue(config.disableThinking)
        XCTAssertEqual(config.maxTokens, 1024)
        XCTAssertNil(config.temperature)
        XCTAssertFalse(config.promptCaching)
        XCTAssertFalse(config.compactOlderScreens)
        XCTAssertEqual(config.requestTimeout, 60)
        XCTAssertEqual(config.providerName, "MiniMax")
        XCTAssertEqual(ModelPreset.ollama.makeConfig(apiKey: "ignored", systemPrompt: "S").apiKey, "")
        XCTAssertTrue(ModelPreset.ollama.makeConfig(systemPrompt: "S").compactOlderScreens)
        XCTAssertEqual(ModelPreset.ollama.makeConfig(systemPrompt: "S").ollamaContextLength, 16384)
    }

    func testPromptCachingDefaultsToAnthropicHostsOnly() {
        XCTAssertTrue(ModelPreset.anthropic.makeConfig(apiKey: key, systemPrompt: "S").promptCaching)
        XCTAssertFalse(ModelPreset.minimax.makeConfig(apiKey: key, systemPrompt: "S").promptCaching)
        XCTAssertFalse(ModelPreset.ollama.makeConfig(systemPrompt: "S").promptCaching)
        XCTAssertFalse(HTTPModelConfig.defaultPromptCaching(backend: .anthropicAPI, baseURL: URL(string: "https://anthropic.example.com")!))
    }

    func testValidation() {
        XCTAssertNil(ModelPreset.minimax.makeConfig(apiKey: key, systemPrompt: "S").validationError())
        XCTAssertEqual(ModelPreset.minimax.makeConfig(apiKey: "  \n", systemPrompt: "S").validationError(), .missingAPIKey(provider: "MiniMax"))
        XCTAssertNil(ModelPreset.ollama.makeConfig(systemPrompt: "S").validationError())
        XCTAssertEqual(ModelPreset.custom.makeConfig(apiKey: key, systemPrompt: "S").validationError(),
                       .missingModel(provider: "api.example.com"))
        var config = ModelPreset.minimax.makeConfig(apiKey: key, systemPrompt: "S")
        config.backend = .claudeCode
        XCTAssertEqual(config.validationError(), .unsupportedBackend)
        config = ModelPreset.minimax.makeConfig(apiKey: key, systemPrompt: "S", baseURL: URL(string: "ftp://x.y")!)
        XCTAssertEqual(config.validationError(), .invalidBaseURL(provider: "x.y"))
        let message = HTTPModelSessionError.missingAPIKey(provider: "MiniMax").errorDescription ?? ""
        XCTAssertTrue(message.contains("API key") && message.contains("Freefall Settings"), message)
    }

    func testConfigNeverPrintsTheAPIKey() {
        let config = ModelPreset.minimax.makeConfig(apiKey: key, systemPrompt: "S")
        var dumped = ""
        dump(config, to: &dumped)
        for text in [config.description, config.debugDescription, "\(config)", String(reflecting: config), dumped] {
            XCTAssertFalse(text.contains(key), text)
            XCTAssertFalse(text.contains("0123456789"), text)
        }
        XCTAssertTrue(config.description.contains("DeepSeek-Flash"))
    }

    func testEndpointNormalization() {
        func messages(_ s: String) -> String { HTTPModelWire.anthropicMessagesURL(URL(string: s)!).absoluteString }
        XCTAssertEqual(messages("https://api.minimax.io/anthropic"), "https://api.minimax.io/anthropic/v1/messages")
        XCTAssertEqual(messages("https://api.minimax.io/anthropic/"), "https://api.minimax.io/anthropic/v1/messages")
        XCTAssertEqual(messages("https://api.anthropic.com"), "https://api.anthropic.com/v1/messages")
        XCTAssertEqual(messages("https://gw.example.org/v1"), "https://gw.example.org/v1/messages")
        XCTAssertEqual(messages("https://gw.example.org/v1/messages/"), "https://gw.example.org/v1/messages")
        func ollama(_ s: String) -> String { HTTPModelWire.ollamaURL(URL(string: s)!, path: "/api/chat").absoluteString }
        XCTAssertEqual(ollama("http://localhost:11434"), "http://localhost:11434/api/chat")
        XCTAssertEqual(ollama("http://localhost:11434/"), "http://localhost:11434/api/chat")
        XCTAssertEqual(ollama("http://localhost:11434/v1/"), "http://localhost:11434/api/chat")
        XCTAssertEqual(ollama("http://127.0.0.1:11434/api"), "http://127.0.0.1:11434/api/chat")
    }

    func testNoThinkingSettingsPerModel() {
        XCTAssertEqual(HTTPModelWire.noThinkingSettings(model: "DeepSeek-Flash").thinking, "disabled")
        XCTAssertEqual(HTTPModelWire.noThinkingSettings(model: "claude-haiku-5-5").thinking, "disabled")
        XCTAssertEqual(HTTPModelWire.noThinkingSettings(model: "claude-sonnet-5-5").thinking, "between_tools")
        let opus = HTTPModelWire.noThinkingSettings(model: "claude-opus-5-5")
        XCTAssertNil(opus.thinking)
        XCTAssertEqual(opus.effort, "low")

        let messages: [HTTPChatMessage] = [.user([.text("hi")])]
        var config = ModelPreset.anthropic.makeConfig(model: "claude-opus-5-5", apiKey: key, systemPrompt: "S")
        var body = HTTPModelWire.anthropicBody(HTTPModelRequestPlan(config: config, messages: messages))
        XCTAssertNil(body["thinking"])
        XCTAssertEqual((body["output_config"] as? [String: Any])?["effort"] as? String, "low")

        config.disableThinking = false
        body = HTTPModelWire.anthropicBody(HTTPModelRequestPlan(config: config, messages: messages))
        XCTAssertNil(body["thinking"], "thinking left to the server's default")
        XCTAssertNil(body["output_config"])
        XCTAssertNil(body["temperature"])

        config.temperature = 0.2
        body = HTTPModelWire.anthropicBody(HTTPModelRequestPlan(config: config, messages: messages))
        XCTAssertEqual(body["temperature"] as? Double, 0.2)
        config.temperature = .nan
        body = HTTPModelWire.anthropicBody(HTTPModelRequestPlan(config: config, messages: messages))
        XCTAssertNil(body["temperature"], "a NaN would make JSONSerialization raise")

        var ollama = ModelPreset.ollama.makeConfig(systemPrompt: "S")
        XCTAssertEqual(HTTPModelWire.ollamaBody(HTTPModelRequestPlan(config: ollama, messages: messages))["think"] as? Bool, false)
        ollama.disableThinking = false
        XCTAssertNil(HTTPModelWire.ollamaBody(HTTPModelRequestPlan(config: ollama, messages: messages))["think"])
    }

    func testHistoryKeepsOnlyTheNewestScreenshotAndMergesConsecutiveUserMessages() {
        let jpegA = Data([1, 2, 3])
        let jpegB = Data([4, 5, 6])
        var history = HTTPModelHistory.appendingUser([.jpeg(jpegA), .text("A")], to: [], compactOlderScreens: false)
        history.append(.assistant("click #1\n"))
        history = HTTPModelHistory.appendingUser([.jpeg(jpegB), .text("B")], to: history, compactOlderScreens: false)
        XCTAssertEqual(history, [
            .user([.text(HTTPModelHistory.omittedScreenshotNote), .text("A")]),
            .assistant("click #1\n"),
            .user([.jpeg(jpegB), .text("B")]),
        ])
        // The B turn produced nothing: C merges into it, and B's screenshot is replaced.
        history = HTTPModelHistory.appendingUser([.jpeg(jpegA), .text("C")], to: history, compactOlderScreens: false)
        XCTAssertEqual(history.count, 3)
        XCTAssertEqual(history[2], .user([.text(HTTPModelHistory.omittedScreenshotNote), .text("B"), .jpeg(jpegA), .text("C")]))
    }

    func testHistoryTrimmingDropsOldestPairsInBatches() {
        var history: [HTTPChatMessage] = []
        for i in 1...61 {
            history.append(.user([.text("u\(i)")]))
            history.append(.assistant("a\(i)"))
        }
        history.append(.user([.text("u62")]))
        XCTAssertEqual(HTTPModelHistory.trimmed(Array(history.prefix(120)), maxTurns: 60, targetTurns: 50).count, 120,
                       "60 turns are kept as they are")
        let trimmed = HTTPModelHistory.trimmed(history, maxTurns: 60, targetTurns: 50)
        XCTAssertEqual(trimmed.filter { $0.role == .user }.count, 50)
        XCTAssertEqual(trimmed.first, .user([.text("u13")]))
        XCTAssertEqual(trimmed.last, .user([.text("u62")]))
        for (a, b) in zip(trimmed, trimmed.dropFirst()) { XCTAssertNotEqual(a.role, b.role) }
    }

    func testOllamaBudgetFitting() {
        var history: [HTTPChatMessage] = []
        for i in 1...20 {
            history.append(.user([.text("u\(i) " + String(repeating: "x", count: 3_000))]))
            history.append(.assistant("a\(i)"))
        }
        history.append(.user([.text("latest " + String(repeating: "y", count: 3_000))]))
        XCTAssertEqual(HTTPModelHistory.fitted(history, budgetTokens: 100_000), history)
        let fitted = HTTPModelHistory.fitted(history, budgetTokens: 10_000)
        XCTAssertLessThanOrEqual(HTTPModelHistory.estimatedTokens(fitted), 7_500)
        XCTAssertEqual(fitted.first?.role, .user)
        XCTAssertEqual(fitted.last, history.last)
        // The newest message is always kept, even when it alone is over budget.
        XCTAssertEqual(HTTPModelHistory.fitted(history, budgetTokens: 10), [history.last!])
    }

    func testHistoryBudgetCompactsOlderScreensBeforeDroppingTurns() {
        let canvas = Canvas(displayFrame: CGRect(x: 0, y: 0, width: 1280, height: 800), size: CGSize(width: 1280, height: 800))
        let elements = (1...110).map {
            UIElementInfo(id: $0, role: "AXButton", label: "Button number \($0)", frame: CGRect(x: 10, y: 7 * $0, width: 40, height: 6))
        }
        let screen = ObservationFormatter.format(ScreenObservation(appName: "Mail", canvas: canvas, elements: elements))
        var history: [HTTPChatMessage] = [.user([.text(TurnMessage.task("email Sam", observation: screen))])]
        for i in 1...6 {
            history.append(.assistant("click #\(i)\nlook\n"))
            history.append(.user([.text(TurnMessage.continuation(observation: screen))]))
        }
        let size = HTTPModelHistory.estimatedTokens(history)
        XCTAssertEqual(HTTPModelHistory.budgeted(history, budgetTokens: size), history, "under budget: untouched")

        let budgeted = HTTPModelHistory.budgeted(history, budgetTokens: size / 2)
        XCTAssertEqual(budgeted.count, history.count, "compacting was enough: no turn dropped")
        XCTAssertLessThanOrEqual(HTTPModelHistory.estimatedTokens(budgeted), size / 2)
        XCTAssertTrue(budgeted[0].joinedText.hasSuffix("<user>email Sam</user>"), "the task instruction survives")
        XCTAssertFalse(budgeted[0].joinedText.contains("#50 button"))
        XCTAssertEqual(budgeted.last, history.last, "the newest screen stays complete")

        let tight = HTTPModelHistory.budgeted(history, budgetTokens: HTTPModelHistory.estimatedTokens([history.last!]) + 50)
        XCTAssertLessThan(tight.count, history.count, "then the oldest turns go")
        XCTAssertEqual(tight.first?.role, .user)
        XCTAssertEqual(tight.last, history.last)

        XCTAssertEqual(ModelPreset.minimax.makeConfig(apiKey: key, systemPrompt: "S").effectiveHistoryTokenBudget, 120_000)
        let ollama = ModelPreset.ollama.makeConfig(systemPrompt: String(repeating: "s", count: 3_000))
        XCTAssertEqual(ollama.effectiveHistoryTokenBudget, 16384 - 1024 - 1001 - 256)
        var custom = ollama
        custom.historyTokenBudget = 5_000
        XCTAssertEqual(custom.effectiveHistoryTokenBudget, 5_000)
    }

    func testCompactingOlderScreensKeepsHeaderFeedbackAndInstruction() {
        let canvas = Canvas(displayFrame: CGRect(x: 0, y: 0, width: 1280, height: 800), size: CGSize(width: 1280, height: 800))
        let elements = (1...30).map {
            UIElementInfo(id: $0, role: "AXButton", label: "Button \($0)", frame: CGRect(x: 10, y: 20 * $0, width: 40, height: 18))
        } + [UIElementInfo(id: 31, role: "AXMenuBarItem", label: "File", frame: .zero, isMenuBarItem: true)]
        let observation = ScreenObservation(appName: "Safari", windowTitle: "Apple", canvas: canvas, elements: elements,
                                            screenshotJPEG: Data([0xFF]), runningApps: ["Safari", "Mail"])
        let text = TurnMessage.task("open apple.com", observation: ObservationFormatter.format(observation, feedback: ["clicked #3 \"Go\""]))
        let compact = HTTPModelHistory.compactScreens(in: text)
        XCTAssertTrue(compact.hasPrefix("<screen time="))
        XCTAssertTrue(compact.contains("app: Safari  window: \"Apple\""))
        XCTAssertTrue(compact.contains(HTTPModelHistory.omittedElementsNote))
        XCTAssertTrue(compact.contains("results of your last commands:\n- clicked #3 'Go'"))
        XCTAssertTrue(compact.contains("</screen>"))
        XCTAssertTrue(compact.hasSuffix("<user>open apple.com</user>"))
        XCTAssertFalse(compact.contains("#7 button"))
        XCTAssertFalse(compact.contains("menu: "))
        XCTAssertFalse(compact.contains("running apps"))
        XCTAssertLessThan(compact.count, text.count / 3)
        XCTAssertEqual(HTTPModelHistory.compactScreens(in: compact), compact, "idempotent")
        XCTAssertEqual(HTTPModelHistory.compactScreens(in: "no screen here #1"), "no screen here #1")
    }

    func testErrorMessagesNeverContainTheAPIKey() {
        let config = ModelPreset.minimax.makeConfig(apiKey: "  \(key)\n", systemPrompt: "S")
        let echoes = [
            #"{"type":"error","error":{"type":"invalid_request_error","message":"bad key \#(key)"}}"#,
            #"{"error":{"message":"key mm-test-KEY-01234… is not valid"}}"#,
            "plain text with the key \(key) in it",
            #"{"base_resp":{"status_code":2013,"status_msg":"invalid params, key=\#(key)"}}"#,
        ]
        for status in [400, 401, 403, 404, 429, 500, 529] {
            for body in echoes {
                let message = HTTPModelErrors.message(for: HTTPModelErrors.failure(status: status, body: body), config: config)
                XCTAssertFalse(message.contains(key), message)
                XCTAssertFalse(message.contains("KEY-0123456"), message)
                XCTAssertFalse(message.contains("mm-test-KEY"), message)
            }
        }
        XCTAssertEqual(HTTPModelErrors.redacted("x \(key) y", secret: key), "x [redacted] y")
        XCTAssertNil(HTTPModelErrors.redacted("x mm-test-KEY-0123 y", secret: key), "a partial echo drops the detail")
        XCTAssertEqual(HTTPModelErrors.sanitizedDetail("<html><body>502</body></html>", secret: key), nil)
        XCTAssertEqual(HTTPModelErrors.sanitizedDetail(String(repeating: "a", count: 500), secret: key)?.count, 240)
    }

    func testErrorMessageMapping() {
        let minimax = ModelPreset.minimax.makeConfig(apiKey: key, systemPrompt: "S")
        let anthropic = ModelPreset.anthropic.makeConfig(apiKey: key, systemPrompt: "S")
        let ollama = ModelPreset.ollama.makeConfig(systemPrompt: "S")
        func message(_ failure: HTTPModelFailure, _ config: HTTPModelConfig) -> String {
            HTTPModelErrors.message(for: failure, config: config)
        }
        let auth = message(.api(status: 401, type: "authentication_error", message: "invalid x-api-key", code: nil), minimax)
        XCTAssertEqual(auth, "MiniMax rejected the API key (invalid api key). Check it in Freefall Settings.")
        XCTAssertTrue(TurnResult(isError: true, subtype: "error", text: auth).looksLikeAuthError)
        XCTAssertTrue(message(.api(status: 403, type: "permission_error", message: nil, code: nil), anthropic)
            .hasPrefix("Anthropic rejected the API key (invalid api key)"))
        XCTAssertEqual(message(.api(status: nil, type: nil, message: "login fail", code: 1004), minimax), auth)

        let nonAuth: [(HTTPModelFailure, HTTPModelConfig, String)] = [
            (.api(status: 429, type: "rate_limit_error", message: "slow down", code: nil), minimax, "rate limiting requests (429)"),
            (.api(status: 500, type: "api_error", message: nil, code: nil), minimax, "server error (HTTP 500)"),
            (.api(status: 529, type: "overloaded_error", message: "Overloaded", code: nil), minimax, "MiniMax is overloaded right now"),
            (.api(status: nil, type: "overloaded_error", message: "Overloaded", code: nil), minimax, "overloaded right now"),
            (.api(status: 404, type: "not_found_error", message: "model: nope", code: nil), minimax, "couldn't find the model \"DeepSeek-Flash\""),
            (.api(status: 402, type: nil, message: nil, code: nil), minimax, "can't pay for DeepSeek-Flash"),
            (.api(status: nil, type: nil, message: "insufficient balance", code: 1008), minimax, "can't pay"),
            (.transport(code: URLError.timedOut.rawValue), minimax, "MiniMax didn't respond within 60 s"),
            (.transport(code: URLError.notConnectedToInternet.rawValue), minimax, "You're offline"),
            (.transport(code: URLError.cannotFindHost.rawValue), minimax, "Couldn't find api.minimax.io"),
            (.transport(code: URLError.networkConnectionLost.rawValue), minimax, "connection to MiniMax was lost"),
            (.truncated, minimax, "closed the connection before the reply finished"),
            (.emptyReply(stopReason: "max_tokens"), minimax, "used up its 1024 output tokens"),
            (.api(status: 404, type: nil, message: "model 'qwen3.6:27b-q4_K_M' not found", code: nil), ollama,
             "Ollama doesn't have qwen3.6:27b-q4_K_M. Run: ollama pull qwen3.6:27b-q4_K_M"),
            (.transport(code: URLError.cannotConnectToHost.rawValue), ollama, "Ollama isn't running. Open the Ollama app or run: ollama serve"),
            (.transport(code: URLError.timedOut.rawValue), ollama, "Ollama didn't respond within 60 s"),
            (.api(status: nil, type: nil, message: "model runner has unexpectedly stopped", code: nil), ollama,
             "Ollama couldn't run qwen3.6:27b-q4_K_M. Details: model runner has unexpectedly stopped"),
        ]
        for (failure, config, expected) in nonAuth {
            let text = message(failure, config)
            XCTAssertTrue(text.contains(expected), "\(failure): \(text)")
            XCTAssertFalse(TurnResult(isError: true, subtype: "error", text: text).looksLikeAuthError, text)
            let lowered = text.lowercased()
            XCTAssertFalse(lowered.contains("auth") || lowered.contains("login") || lowered.contains("log in"),
                           "AgentController would replace this with its sign-in hint: \(text)")
        }
        var remote = ollama
        remote.baseURL = URL(string: "http://gpu-box.lan:11434")!
        XCTAssertTrue(message(.transport(code: URLError.cannotConnectToHost.rawValue), remote).contains("gpu-box.lan:11434"))
    }
}

// MARK: - Session tests (stubbed network)

@MainActor
final class HTTPModelSessionTests: XCTestCase {
    static let key = "mm-test-KEY-0123456789abcdef" // gitleaks:allow (upstream test fixture, not a key)
    private let jpeg1 = Data([0xFF, 0xD8, 0xFF, 0x01])
    private let jpeg2 = Data([0xFF, 0xD8, 0xFF, 0x02])

    private var server: StubServer!
    private var urlSession: URLSession!
    private var config: HTTPModelConfig?
    private var session: HTTPModelSession?
    private var events: [ClaudeEvent] = []

    override func setUp() async throws {
        server = StubServer()
        urlSession = server.makeURLSession()
        config = ModelPreset.minimax.makeConfig(apiKey: Self.key, systemPrompt: "SYSTEM PROMPT")
        events = []
    }

    override func tearDown() async throws {
        session?.shutdown()
        session = nil
        // Not invalidated: a fire-and-forget warm-up may still be about to use it. Requests that arrive
        // after unregistering fail with "cannot connect" and never reach another test's server.
        server.unregister()
    }

    @discardableResult
    private func makeSession(recordEvents: Bool = true) -> HTTPModelSession {
        let session = HTTPModelSession(configProvider: { [unowned self] in self.config }, urlSession: urlSession,
                                       effortStore: .inMemoryOnly)
        // These tests check how one failed attempt is reported; HTTPModelRetryTests cover retries.
        session.retryPolicy = .none
        if recordEvents { session.eventHandler = { [unowned self] in self.events.append($0) } }
        self.session = session
        return session
    }

    private var results: [TurnResult] {
        events.compactMap { if case let .result(r) = $0 { return r } else { return nil } }
    }

    private var deltas: String {
        events.compactMap { if case let .textDelta(t) = $0 { return t } else { return nil } }.joined()
    }

    private var syntheticTexts: [String] {
        events.compactMap { if case let .assistant(t, true) = $0 { return t } else { return nil } }
    }

    /// Events other than `.initialized`.
    private var turnEvents: [ClaudeEvent] {
        events.filter { if case .initialized = $0 { return false } else { return true } }
    }

    private func waitForResults(_ count: Int, file: StaticString = #filePath, line: UInt = #line) async {
        await waitUntil("\(count) result(s)", file: file, line: line) { self.results.count >= count }
    }

    private func texts(_ message: [String: Any]) -> [String] {
        (message["content"] as? [[String: Any]] ?? []).compactMap { $0["type"] as? String == "text" ? $0["text"] as? String : nil }
    }

    private func images(_ message: [String: Any]) -> [String] {
        (message["content"] as? [[String: Any]] ?? []).compactMap {
            $0["type"] as? String == "image" ? ($0["source"] as? [String: Any])?["data"] as? String : nil
        }
    }

    /// Runs one turn that fails and returns the synthetic notice and the result.
    private func failingTurn(_ response: StubResponse) async throws -> (notice: String, result: TurnResult) {
        server.enqueueChat(response)
        let session = self.session ?? makeSession()
        try session.send(text: "go", imageJPEG: nil, priority: nil)
        await waitForResults(1)
        let result = try XCTUnwrap(results.last)
        XCTAssertTrue(result.isError)
        XCTAssertEqual(result.subtype, "error")
        XCTAssertEqual(result.terminalReason, TurnResult.modelAPIErrorReason)
        let notice = try XCTUnwrap(syntheticTexts.last)
        XCTAssertEqual(result.text, notice)
        // The synthetic notice comes right before the result.
        let resultIndex = try XCTUnwrap(events.lastIndex { if case .result = $0 { return true } else { return false } })
        XCTAssertEqual(events[resultIndex - 1], .assistant(text: notice, synthetic: true))
        XCTAssertFalse(notice.contains(Self.key))
        return (notice, result)
    }

    // MARK: Streaming and ordering

    func testStreamingTurnDeliversOrderedEventsAndOneResult() async throws {
        server.enqueueChat(.sse(SSE.reply(["click #3\n", "key cmd+t\n", "done"], input: 321, output: 17, cacheRead: 300),
                                chunkSize: 5))
        let session = makeSession()
        try session.send(text: "hello", imageJPEG: nil, priority: nil)
        XCTAssertTrue(session.isRunning)
        XCTAssertTrue(events.isEmpty, "nothing is delivered from inside send()")
        await waitForResults(1)

        guard case let .initialized(sessionID, model) = events.first else { return XCTFail("expected init first: \(events)") }
        XCTAssertFalse(sessionID.isEmpty)
        XCTAssertEqual(model, "DeepSeek-Flash")
        let turn = turnEvents
        XCTAssertEqual(turn.first, .messageStart)
        XCTAssertEqual(turn.filter { $0 == .messageStart }.count, 1)
        XCTAssertEqual(turn.dropFirst().prefix(3), [.textDelta("click #3\n"), .textDelta("key cmd+t\n"), .textDelta("done")])
        XCTAssertEqual(Array(turn.suffix(3).prefix(2)), [.messageStop, .assistant(text: "click #3\nkey cmd+t\ndone", synthetic: false)])
        XCTAssertEqual(results.count, 1)
        let result = try XCTUnwrap(results.first)
        XCTAssertFalse(result.isError)
        XCTAssertEqual(result.subtype, "success")
        XCTAssertEqual(result.text, "click #3\nkey cmd+t\ndone")
        XCTAssertEqual(result.inputTokens, 321)
        XCTAssertEqual(result.outputTokens, 17)
        XCTAssertEqual(result.cacheReadTokens, 300)
        XCTAssertNotNil(result.durationMs)
        XCTAssertFalse(result.looksLikeAuthError)
        await settle()
        XCTAssertEqual(results.count, 1)
    }

    func testThinkingDeltasAreIgnored() async throws {
        server.enqueueChat(.sse(SSE.reply(["done"], thinking: ["secret reasoning about the screen"]), chunkSize: 11))
        try makeSession().send(text: "hi", imageJPEG: nil, priority: nil)
        await waitForResults(1)
        XCTAssertEqual(deltas, "done")
        XCTAssertEqual(results.first?.text, "done")
        XCTAssertFalse(events.contains { "\($0)".contains("secret") })
    }

    func testRequestHeadersAndBody() async throws {
        try makeSession().send(text: "open safari", imageJPEG: jpeg1, priority: nil)
        await waitForResults(1)
        let request = try XCTUnwrap(server.chatRequests.first)
        XCTAssertEqual(request.method, "POST")
        XCTAssertEqual(request.url.absoluteString, "https://api.minimax.io/anthropic/v1/messages")
        XCTAssertEqual(request.header("x-api-key"), Self.key)
        XCTAssertEqual(request.header("anthropic-version"), "2023-06-01")
        XCTAssertEqual(request.header("content-type"), "application/json")
        XCTAssertNil(request.header("authorization"))
        XCTAssertEqual(request.header("X-Stub-Server"), server.id, "stub routing is per test")
        let json = request.json
        XCTAssertEqual(json["model"] as? String, "DeepSeek-Flash")
        XCTAssertEqual(json["max_tokens"] as? Int, 1024)
        XCTAssertEqual(json["stream"] as? Bool, true)
        XCTAssertEqual(json["system"] as? String, "SYSTEM PROMPT")
        XCTAssertEqual(json["thinking"] as? [String: String], ["type": "disabled"])
        XCTAssertNil(json["temperature"])
        XCTAssertNil(json["output_config"])
        XCTAssertFalse(request.bodyText.contains("cache_control"))
        let messages = request.messages
        XCTAssertEqual(messages.count, 1)
        XCTAssertEqual(messages[0]["role"] as? String, "user")
        let content = try XCTUnwrap(messages[0]["content"] as? [[String: Any]])
        XCTAssertEqual(content.count, 2)
        XCTAssertEqual(content[0]["type"] as? String, "image", "the screenshot goes before the text")
        XCTAssertEqual(content[0]["source"] as? [String: String],
                       ["type": "base64", "media_type": "image/jpeg", "data": jpeg1.base64EncodedString()])
        XCTAssertEqual(content[1] as? [String: String], ["type": "text", "text": "open safari"])
    }

    func testExampleExchangeGoesFirstOnEveryRequestButNotIntoTheHistory() async throws {
        config?.exampleUser = "EXAMPLE TASK"
        config?.exampleReply = "key cmd+alt+l\nlook"
        server.enqueueChat(.sse(SSE.reply(["look\n"])), .sse(SSE.reply(["done"])))
        let session = makeSession()
        try session.send(text: "A", imageJPEG: nil, priority: nil)
        await waitForResults(1)
        try session.send(text: "B", imageJPEG: nil, priority: nil)
        await waitForResults(2)
        for (index, request) in server.chatRequests.enumerated() {
            let messages = request.messages
            XCTAssertEqual(messages.count, 2 + 1 + index * 2)
            XCTAssertEqual(texts(messages[0]), ["EXAMPLE TASK"])
            XCTAssertEqual(messages[1]["role"] as? String, "assistant")
            XCTAssertEqual(texts(messages[1]), ["key cmd+alt+l\nlook"])
            XCTAssertEqual(texts(messages[2]), ["A"])
        }
        XCTAssertEqual(session.historySnapshot.count, 4, "the example is never stored in the history")
    }

    func testOnlyTheLatestUserMessageKeepsItsImage() async throws {
        server.enqueueChat(.sse(SSE.reply(["look\n"])), .sse(SSE.reply(["done"])))
        let session = makeSession()
        try session.send(text: "A", imageJPEG: jpeg1, priority: nil)
        await waitForResults(1)
        try session.send(text: "B", imageJPEG: jpeg2, priority: nil)
        await waitForResults(2)
        let messages = try XCTUnwrap(server.chatRequests.last?.messages)
        XCTAssertEqual(messages.map { $0["role"] as? String }, ["user", "assistant", "user"])
        XCTAssertEqual(texts(messages[0]), [HTTPModelHistory.omittedScreenshotNote, "A"])
        XCTAssertEqual(images(messages[0]), [])
        XCTAssertEqual(texts(messages[1]), ["look\n"])
        XCTAssertEqual(images(messages[2]), [jpeg2.base64EncodedString()])
        XCTAssertEqual(texts(messages[2]), ["B"])
    }

    func testQueuedSendsRunOneAtATimeInOrder() async throws {
        let gate = StubGate()
        server.enqueueChat(.sse(SSE.start() + SSE.textBlockStart() + SSE.text("first\n"), then: gate, SSE.blockStop() + SSE.end()),
                           .sse(SSE.reply(["second"])))
        let session = makeSession()
        try session.send(text: "A", imageJPEG: nil, priority: nil)
        try session.send(text: "B", imageJPEG: nil, priority: nil)
        await waitUntil("first delta") { self.deltas == "first\n" }
        await settle()
        XCTAssertEqual(server.chatRequests.count, 1, "B waits until A is finished")
        XCTAssertEqual(session.queuedTurnCount, 1)
        gate.open()
        await waitForResults(2)
        XCTAssertEqual(results.map(\.text), ["first\n", "second"])
        let messages = server.chatRequests[1].messages
        XCTAssertEqual(messages.map { $0["role"] as? String }, ["user", "assistant", "user"])
        XCTAssertEqual(messages.map { texts($0) }, [["A"], ["first\n"], ["B"]])
        // All of A's events come before any of B's.
        let firstResult = try XCTUnwrap(turnEvents.firstIndex { if case .result = $0 { return true } else { return false } })
        XCTAssertEqual(turnEvents[firstResult + 1], .messageStart)
        XCTAssertFalse(turnEvents[..<firstResult].contains(.textDelta("second")))
    }

    func testEverySendProducesExactlyOneResultEvenWhenOneFails() async throws {
        server.enqueueChat(.sse(SSE.reply(["one"])),
                           .json(status: 500, #"{"type":"error","error":{"type":"api_error","message":"Internal server error"}}"#),
                           .sse(SSE.reply(["three"])))
        let session = makeSession()
        for text in ["1", "2", "3"] { try session.send(text: text, imageJPEG: nil, priority: nil) }
        await waitForResults(3)
        await settle()
        XCTAssertEqual(results.count, 3)
        XCTAssertEqual(results.map(\.isError), [false, true, false])
        XCTAssertEqual(results[0].text, "one")
        XCTAssertEqual(results[1].subtype, "error")
        XCTAssertEqual(results[1].terminalReason, TurnResult.modelAPIErrorReason)
        XCTAssertTrue(results[1].text?.contains("server error (HTTP 500)") ?? false, results[1].text ?? "")
        XCTAssertEqual(results[2].text, "three")
        // The failed turn left no assistant reply: "3" was merged into "2" (roles still alternate).
        let messages = server.chatRequests[2].messages
        XCTAssertEqual(messages.map { $0["role"] as? String }, ["user", "assistant", "user"])
        XCTAssertEqual(texts(messages[2]), ["2", "3"])
    }

    // MARK: Interrupts

    func testInterruptMidStreamEmitsOneResultAndKeepsThePartialText() async throws {
        let gate = StubGate()
        server.enqueueChat(.sse(SSE.start() + SSE.textBlockStart() + SSE.text("click #1\n") + SSE.text("cli"), then: gate,
                                SSE.text("ck #2\n") + SSE.blockStop() + SSE.end()),
                           .sse(SSE.reply(["done"])))
        let session = makeSession()
        try session.send(text: "A", imageJPEG: nil, priority: nil)
        await waitUntil("partial text") { self.deltas == "click #1\ncli" }
        let before = events.count
        session.interrupt()
        XCTAssertEqual(events.count, before, "nothing is delivered from inside interrupt()")
        XCTAssertFalse(session.hasActiveTurn)
        await waitForResults(1)
        XCTAssertEqual(events.count, before + 2)
        XCTAssertEqual(events[before], .messageStop)
        let result = try XCTUnwrap(results.first)
        XCTAssertFalse(result.isError)
        XCTAssertEqual(result.subtype, "interrupted")
        XCTAssertEqual(result.terminalReason, "interrupted")

        gate.open()
        await settle(80)
        XCTAssertEqual(events.count, before + 2, "the aborted stream delivers nothing more")
        XCTAssertEqual(session.historySnapshot, [.user([.text("A")]), .assistant("click #1\ncli")])

        try session.send(text: "B", imageJPEG: nil, priority: nil)
        await waitForResults(2)
        let messages = server.chatRequests[1].messages
        XCTAssertEqual(messages.map { texts($0) }, [["A"], ["click #1\ncli"], ["B"]])
    }

    func testInterruptBeforeAnyOutputMergesTheNextUserMessage() async throws {
        let gate = StubGate()
        server.enqueueChat(StubResponse(steps: [.wait(gate), .data(Data(SSE.reply(["late"]).utf8))]), .sse(SSE.reply(["done"])))
        let session = makeSession()
        try session.send(text: "A", imageJPEG: jpeg1, priority: nil)
        await waitUntil("request sent") { self.server.chatRequests.count == 1 }
        session.interrupt()
        await waitForResults(1)
        XCTAssertEqual(turnEvents, [results[0]].map { .result($0) }, "no messageStop: no message had started")
        XCTAssertEqual(results[0].subtype, "interrupted")

        try session.send(text: "B", imageJPEG: jpeg2, priority: nil)
        await waitForResults(2)
        let messages = server.chatRequests[1].messages
        XCTAssertEqual(messages.count, 1, "never two consecutive user messages")
        XCTAssertEqual(texts(messages[0]), [HTTPModelHistory.omittedScreenshotNote, "A", "B"])
        XCTAssertEqual(images(messages[0]), [jpeg2.base64EncodedString()])
        gate.open()
    }

    func testInterruptWhenIdleEmitsNothing() async throws {
        let session = makeSession()
        session.interrupt()
        try session.start()
        await waitUntil { self.events.count == 1 }
        session.interrupt()
        await settle()
        XCTAssertEqual(events.count, 1)
        try session.send(text: "A", imageJPEG: nil, priority: nil)
        await waitForResults(1)
        let count = events.count
        session.interrupt()
        await settle()
        XCTAssertEqual(events.count, count)
    }

    func testInterruptLetsTheQueuedTurnRun() async throws {
        let gate = StubGate()
        server.enqueueChat(.sse(SSE.start() + SSE.textBlockStart() + SSE.text("a"), then: gate, SSE.blockStop() + SSE.end()),
                           .sse(SSE.reply(["b"])))
        let session = makeSession()
        try session.send(text: "A", imageJPEG: nil, priority: nil)
        try session.send(text: "B", imageJPEG: nil, priority: nil)
        await waitUntil { self.deltas == "a" }
        session.interrupt()
        await waitForResults(2)
        XCTAssertEqual(results.map(\.subtype), ["interrupted", "success"])
        XCTAssertEqual(results[1].text, "b")
        XCTAssertEqual(server.chatRequests[1].messages.map { texts($0) }, [["A"], ["a"], ["B"]])
        gate.open()
    }

    func testPriorityNowInterruptsTheRunningTurn() async throws {
        let gate = StubGate()
        server.enqueueChat(.sse(SSE.start(), then: gate, SSE.end()), .sse(SSE.reply(["now"])))
        let session = makeSession()
        try session.send(text: "A", imageJPEG: nil, priority: nil)
        await waitUntil { self.events.contains(.messageStart) }
        try session.send(text: "B", imageJPEG: nil, priority: .now)
        await waitForResults(2)
        XCTAssertEqual(results.map(\.subtype), ["interrupted", "success"])
        gate.open()
    }

    // MARK: Errors

    func testUnauthorized() async throws {
        let (notice, result) = try await failingTurn(.json(status: 401,
            #"{"type":"error","error":{"type":"authentication_error","message":"invalid api key \#(Self.key)"}}"#))
        XCTAssertEqual(notice, "MiniMax rejected the API key (invalid api key). Check it in Freefall Settings.")
        XCTAssertTrue(result.looksLikeAuthError)
    }

    func testForbiddenOnAnthropicNamesTheProvider() async throws {
        config = ModelPreset.anthropic.makeConfig(apiKey: Self.key, systemPrompt: "S")
        let (notice, result) = try await failingTurn(.json(status: 403,
            #"{"type":"error","error":{"type":"permission_error","message":"nope"}}"#))
        XCTAssertTrue(notice.hasPrefix("Anthropic rejected the API key (invalid api key)"), notice)
        XCTAssertTrue(result.looksLikeAuthError)
    }

    func testRateLimited() async throws {
        let (notice, result) = try await failingTurn(.json(status: 429,
            #"{"type":"error","error":{"type":"rate_limit_error","message":"Too many requests"}}"#))
        XCTAssertEqual(notice, "MiniMax is rate limiting requests (429). Wait a moment, then try again. Details: Too many requests")
        XCTAssertFalse(result.looksLikeAuthError)
    }

    func testServerErrorAndOverloaded() async throws {
        let (notice, _) = try await failingTurn(.json(status: 502, "<html><body>Bad gateway</body></html>"))
        XCTAssertEqual(notice, "MiniMax had a server error (HTTP 502). Try again in a moment.")
        events = []
        let (overloaded, _) = try await failingTurn(.json(status: 529,
            #"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#))
        XCTAssertEqual(overloaded, "MiniMax is overloaded right now. Try again in a moment.")
    }

    func testSSEErrorEventMidStreamKeepsPartialText() async throws {
        let (notice, _) = try await failingTurn(.sse(SSE.start() + SSE.textBlockStart() + SSE.text("click #1\n")
            + SSE.error("overloaded_error", "Overloaded")))
        XCTAssertEqual(notice, "MiniMax is overloaded right now. Try again in a moment.")
        XCTAssertEqual(Array(turnEvents.prefix(2)), [.messageStart, .textDelta("click #1\n")])
        XCTAssertFalse(turnEvents.contains(.messageStop), "a broken message is not reported as complete")
        XCTAssertEqual(session?.historySnapshot, [.user([.text("go")]), .assistant("click #1\n")])
    }

    func testTimeoutsAndLostConnections() async throws {
        let (timeout, _) = try await failingTurn(.failure(.timedOut))
        XCTAssertEqual(timeout, "MiniMax didn't respond within 60 s. Check your internet connection and try again.")
        events = []
        let (lost, _) = try await failingTurn(StubResponse(steps: [.data(Data((SSE.start() + SSE.textBlockStart()).utf8)),
                                                                   .fail(.networkConnectionLost)]))
        XCTAssertEqual(lost, "The connection to MiniMax was lost. Try again.")
        events = []
        let (truncated, _) = try await failingTurn(.sse(SSE.start() + SSE.textBlockStart() + SSE.text("click #1\n")))
        XCTAssertEqual(truncated, "MiniMax closed the connection before the reply finished. Try again.")
    }

    func testJSONErrorBodyWithStatus200() async throws {
        var response = StubResponse.json(status: 200,
            #"{"base_resp":{"status_code":1004,"status_msg":"login fail: Please carry the API secret key"}}"#)
        response.headers["Content-Type"] = "application/json; charset=utf-8"
        let (notice, result) = try await failingTurn(response)
        XCTAssertEqual(notice, "MiniMax rejected the API key (invalid api key). Check it in Freefall Settings.")
        XCTAssertTrue(result.looksLikeAuthError)
    }

    func testNonStreamingJSONReplyIsAccepted() async throws {
        server.enqueueChat(.json(status: 200, #"""
            {"id":"msg_1","type":"message","role":"assistant","model":"DeepSeek-Flash","stop_reason":"end_turn",
             "content":[{"type":"thinking","thinking":"x"},{"type":"text","text":"click #2\ndone"}],
             "usage":{"input_tokens":50,"output_tokens":6}}
            """#))
        try makeSession().send(text: "go", imageJPEG: nil, priority: nil)
        await waitForResults(1)
        XCTAssertEqual(results.first?.text, "click #2\ndone")
        XCTAssertEqual(results.first?.isError, false)
        XCTAssertEqual(results.first?.inputTokens, 50)
        XCTAssertEqual(deltas, "click #2\ndone")
    }

    func testEmptyReplyIsAnError() async throws {
        let (notice, _) = try await failingTurn(.sse(SSE.start() + SSE.thinking("only thinking") + SSE.end(stopReason: "max_tokens")))
        XCTAssertEqual(notice, "DeepSeek-Flash used up its 1024 output tokens without replying. Try again.")
    }

    func testNoConsecutiveUserMessagesAfterAFailure() async throws {
        _ = try await failingTurn(.json(status: 401, #"{"type":"error","error":{"type":"authentication_error","message":"x"}}"#))
        try session?.send(text: "again", imageJPEG: nil, priority: nil)
        await waitForResults(2)
        let messages = server.chatRequests[1].messages
        XCTAssertEqual(messages.count, 1)
        XCTAssertEqual(texts(messages[0]), ["go", "again"])
    }

    func testRejectedThinkingSettingIsRetriedWithoutIt() async throws {
        server.enqueueChat(.json(status: 400,
            #"{"type":"error","error":{"type":"invalid_request_error","message":"thinking.type: 'disabled' is not supported for this model"}}"#),
                           .sse(SSE.reply(["a"])), .sse(SSE.reply(["b"])))
        let session = makeSession()
        try session.send(text: "1", imageJPEG: nil, priority: nil)
        await waitForResults(1)
        XCTAssertEqual(results.first?.text, "a")
        XCTAssertEqual(results.first?.isError, false)
        XCTAssertEqual(server.chatRequests.count, 2)
        XCTAssertNotNil(server.chatRequests[0].json["thinking"])
        XCTAssertNil(server.chatRequests[1].json["thinking"])
        try session.send(text: "2", imageJPEG: nil, priority: nil)
        await waitForResults(2)
        XCTAssertNil(server.chatRequests[2].json["thinking"], "remembered for later turns")
    }

    func testPromptCachingMarksSystemAndLastUserBlock() async throws {
        config = ModelPreset.anthropic.makeConfig(apiKey: Self.key, systemPrompt: "SYS")
        server.enqueueChat(.sse(SSE.reply(["look\n"])), .sse(SSE.reply(["done"])))
        let session = makeSession()
        try session.send(text: "A", imageJPEG: nil, priority: nil)
        await waitForResults(1)
        try session.send(text: "B", imageJPEG: jpeg1, priority: nil)
        await waitForResults(2)
        let request = server.chatRequests[1]
        XCTAssertEqual(request.url.absoluteString, "https://api.anthropic.com/v1/messages")
        let system = try XCTUnwrap(request.json["system"] as? [[String: Any]])
        XCTAssertEqual(system.count, 1)
        XCTAssertEqual(system[0]["text"] as? String, "SYS")
        XCTAssertEqual(system[0]["cache_control"] as? [String: String], ["type": "ephemeral"])
        XCTAssertEqual(request.json["thinking"] as? [String: String], ["type": "disabled"], "Haiku 5.5 accepts disabled")
        let messages = request.messages
        let firstUser = try XCTUnwrap(messages[0]["content"] as? [[String: Any]])
        XCTAssertTrue(firstUser.allSatisfy { $0["cache_control"] == nil })
        let lastUser = try XCTUnwrap(messages[2]["content"] as? [[String: Any]])
        XCTAssertNil(lastUser[0]["cache_control"])
        XCTAssertEqual(lastUser.last?["cache_control"] as? [String: String], ["type": "ephemeral"])
        XCTAssertEqual(request.bodyText.components(separatedBy: "cache_control").count - 1, 2, "two breakpoints")
    }

    func testHistoryIsCapped() async throws {
        let session = makeSession()
        session.historyTurnLimit = 3
        session.historyTrimTarget = 2
        for i in 1...4 {
            server.enqueueChat(.sse(SSE.reply(["r\(i)"])))
            try session.send(text: "u\(i)", imageJPEG: nil, priority: nil)
            await waitForResults(i)
        }
        XCTAssertEqual(server.chatRequests[2].messages.count, 5)
        XCTAssertEqual(server.chatRequests[3].messages.map { texts($0) }, [["u3"], ["r3"], ["u4"]])
    }

    func testLongConversationsStayWithinTheHistoryBudget() async throws {
        config?.historyTokenBudget = 4_000
        let canvas = Canvas(displayFrame: CGRect(x: 0, y: 0, width: 1280, height: 800), size: CGSize(width: 1280, height: 800))
        let elements = (1...110).map {
            UIElementInfo(id: $0, role: "AXButton", label: "Button number \($0)", frame: CGRect(x: 10, y: 7 * $0, width: 40, height: 6))
        }
        let screen = ObservationFormatter.format(ScreenObservation(appName: "Mail", canvas: canvas, elements: elements))
        let session = makeSession()
        try session.send(text: TurnMessage.task("email Sam", observation: screen), imageJPEG: nil, priority: nil)
        for turn in 1...3 {
            server.enqueueChat(.sse(SSE.reply(["click #\(turn)\nlook\n"])))
            await waitForResults(turn)
            try session.send(text: TurnMessage.continuation(observation: screen), imageJPEG: nil, priority: nil)
        }
        server.enqueueChat(.sse(SSE.reply(["done"])))
        await waitForResults(4)
        let first = try XCTUnwrap(server.chatRequests.first)
        XCTAssertTrue(texts(first.messages[0]).first?.contains("#50 button") ?? false, "under budget: sent in full")
        let last = try XCTUnwrap(server.chatRequests.last)
        XCTAssertEqual(last.messages.count, 7, "no turn had to be dropped")
        XCTAssertTrue(texts(last.messages[0]).first?.hasSuffix("<user>email Sam</user>") ?? false)
        XCTAssertFalse(texts(last.messages[0]).first?.contains("#50 button") ?? true, "older screens compacted")
        XCTAssertTrue(texts(last.messages[6]).first?.contains("#50 button") ?? false, "the newest screen is complete")
    }

    // MARK: Lifecycle

    func testRestartDropsTurnsSilentlyAndClearsHistory() async throws {
        let gate = StubGate()
        server.enqueueChat(.sse(SSE.reply(["one"])),
                           .sse(SSE.start() + SSE.textBlockStart() + SSE.text("two"), then: gate, SSE.blockStop() + SSE.end()),
                           .sse(SSE.reply(["three"])))
        let session = makeSession()
        try session.send(text: "A", imageJPEG: nil, priority: nil)
        await waitForResults(1)
        try session.send(text: "B", imageJPEG: nil, priority: nil)
        try session.send(text: "B2", imageJPEG: nil, priority: nil)
        await waitUntil { self.deltas.hasSuffix("two") }
        try session.restart(config: nil)
        XCTAssertTrue(session.isRunning)
        XCTAssertTrue(session.historySnapshot.isEmpty)
        XCTAssertEqual(session.queuedTurnCount, 0)
        await settle(60)
        gate.open()
        await settle(60)
        XCTAssertEqual(results.count, 1, "no results for dropped turns")
        guard case .initialized = events.last else { return XCTFail("a restart reports a fresh session: \(events)") }
        try session.send(text: "C", imageJPEG: nil, priority: nil)
        await waitForResults(2)
        XCTAssertEqual(results.last?.text, "three")
        XCTAssertEqual(server.chatRequests.last?.messages.map { texts($0) }, [["C"]])
    }

    func testShutdownDropsEverythingAndSendRestarts() async throws {
        let gate = StubGate()
        server.enqueueChat(.sse(SSE.start() + SSE.textBlockStart() + SSE.text("x"), then: gate, SSE.blockStop() + SSE.end()),
                           .sse(SSE.reply(["fresh"])))
        let session = makeSession()
        try session.send(text: "A", imageJPEG: nil, priority: nil)
        await waitUntil { self.deltas == "x" }
        session.shutdown()
        XCTAssertFalse(session.isRunning)
        gate.open()
        await settle(60)
        XCTAssertTrue(results.isEmpty)
        try session.send(text: "B", imageJPEG: nil, priority: nil)
        XCTAssertTrue(session.isRunning)
        await waitForResults(1)
        XCTAssertEqual(results.first?.text, "fresh")
        XCTAssertEqual(server.chatRequests.last?.messages.map { texts($0) }, [["B"]])
    }

    func testStartValidatesTheConfiguration() async throws {
        let session = makeSession()
        config = ModelPreset.minimax.makeConfig(apiKey: "", systemPrompt: "S")
        XCTAssertThrowsError(try session.start()) { error in
            let message = (error as? LocalizedError)?.errorDescription ?? ""
            XCTAssertEqual(message, "Add your MiniMax API key in Freefall Settings.")
        }
        XCTAssertFalse(session.isRunning)
        XCTAssertThrowsError(try session.send(text: "x", imageJPEG: nil, priority: nil))
        config = nil
        XCTAssertThrowsError(try session.start()) { XCTAssertEqual($0 as? HTTPModelSessionError, .notConfigured) }
        XCTAssertThrowsError(try session.restart(config: nil))
        await settle()
        XCTAssertTrue(server.requests.isEmpty)
        XCTAssertTrue(events.isEmpty)

        // Ollama not running is not a start() error (the turn reports it).
        config = ModelPreset.ollama.makeConfig(systemPrompt: "S")
        server.answerEverything(with: .failure(.cannotConnectToHost))
        XCTAssertNoThrow(try session.start())
        XCTAssertTrue(session.isRunning)
    }

    func testKeyRemovedMidConversationFailsTheTurn() async throws {
        let session = makeSession()
        try session.start()
        config?.apiKey = ""
        try session.send(text: "x", imageJPEG: nil, priority: nil)
        await waitForResults(1)
        XCTAssertEqual(results.first?.text, "Add your MiniMax API key in Freefall Settings.")
        XCTAssertTrue(results.first?.isError ?? false)
        XCTAssertTrue(server.chatRequests.isEmpty)
    }

    func testStartReportsInitAndWarmsUpOnce() async throws {
        let session = makeSession()
        try session.start()
        XCTAssertTrue(events.isEmpty, "delivered asynchronously")
        await waitUntil { self.events.count == 1 }
        guard case let .initialized(sessionID, model) = events[0] else { return XCTFail("\(events)") }
        XCTAssertFalse(sessionID.isEmpty)
        XCTAssertEqual(model, "DeepSeek-Flash")
        await waitUntil("warm-up") { self.server.requests.contains { $0.method == "HEAD" } }
        let warm = try XCTUnwrap(server.requests.first { $0.method == "HEAD" })
        XCTAssertEqual(warm.url.absoluteString, "https://api.minimax.io/anthropic/v1/messages")
        XCTAssertNil(warm.header("x-api-key"), "the warm-up never carries the key")
        session.warmUp()
        session.warmUp()
        try session.start()
        await settle(80)
        XCTAssertEqual(server.requests.filter { $0.method == "HEAD" }.count, 1, "rate limited")
        XCTAssertEqual(events.count, 1, "start() while running does nothing")
        session.warmUpInterval = .zero
        session.warmUp()
        await waitUntil { self.server.requests.filter { $0.method == "HEAD" }.count == 2 }
        XCTAssertTrue(server.chatRequests.isEmpty, "warming up never sends a (billed) message")
    }

    // MARK: Ollama

    func testOllamaStreamingAndRequestBody() async throws {
        config = ModelPreset.ollama.makeConfig(systemPrompt: "SYS")
        server.enqueueChat(.ndjson(NDJSON.chunk("", thinking: "hmm") + NDJSON.chunk("click ") + NDJSON.chunk("#3\n")
            + NDJSON.chunk("done") + NDJSON.done(prompt: 200, eval: 12), chunkSize: 7))
        try makeSession().send(text: "look", imageJPEG: jpeg1, priority: nil)
        await waitForResults(1)
        let result = try XCTUnwrap(results.first)
        XCTAssertFalse(result.isError)
        XCTAssertEqual(result.text, "click #3\ndone")
        XCTAssertEqual(result.inputTokens, 200)
        XCTAssertEqual(result.outputTokens, 12)
        XCTAssertEqual(turnEvents.first, .messageStart)
        XCTAssertEqual(deltas, "click #3\ndone")
        XCTAssertEqual(Array(turnEvents.suffix(3).prefix(2)), [.messageStop, .assistant(text: "click #3\ndone", synthetic: false)])

        let request = try XCTUnwrap(server.chatRequests.first)
        XCTAssertEqual(request.url.absoluteString, "http://localhost:11434/api/chat")
        XCTAssertNil(request.header("x-api-key"))
        let json = request.json
        XCTAssertEqual(json["model"] as? String, "qwen3.6:27b-q4_K_M")
        XCTAssertEqual(json["stream"] as? Bool, true)
        XCTAssertEqual(json["think"] as? Bool, false)
        XCTAssertEqual(json["keep_alive"] as? String, "30m")
        let options = try XCTUnwrap(json["options"] as? [String: Any])
        XCTAssertEqual(options["num_ctx"] as? Int, 16384)
        XCTAssertEqual(options["num_predict"] as? Int, 1024)
        let messages = request.messages
        XCTAssertEqual(messages.count, 2)
        XCTAssertEqual(messages[0]["role"] as? String, "system")
        XCTAssertEqual(messages[0]["content"] as? String, "SYS")
        XCTAssertEqual(messages[1]["role"] as? String, "user")
        XCTAssertEqual(messages[1]["content"] as? String, "look")
        XCTAssertEqual(messages[1]["images"] as? [String], [jpeg1.base64EncodedString()])
    }

    func testOllamaWarmUpPreloadsTheModel() async throws {
        config = ModelPreset.ollama.makeConfig(systemPrompt: "SYS")
        try makeSession().start()
        await waitUntil("preload") { self.server.requests.contains { $0.path == "/api/generate" } }
        let preload = try XCTUnwrap(server.requests.first { $0.path == "/api/generate" })
        XCTAssertEqual(preload.method, "POST")
        XCTAssertEqual(preload.json["model"] as? String, "qwen3.6:27b-q4_K_M")
        XCTAssertEqual(preload.json["keep_alive"] as? String, "30m")
        XCTAssertNil(preload.json["prompt"], "no prompt: load only")
    }

    func testOllamaErrors() async throws {
        config = ModelPreset.ollama.makeConfig(systemPrompt: "SYS")
        let (missing, _) = try await failingTurn(.json(status: 404, #"{"error":"model 'qwen3.6:27b-q4_K_M' not found"}"#))
        XCTAssertEqual(missing, "Ollama doesn't have qwen3.6:27b-q4_K_M. Run: ollama pull qwen3.6:27b-q4_K_M")
        events = []
        let (down, _) = try await failingTurn(.failure(.cannotConnectToHost))
        XCTAssertEqual(down, "Ollama isn't running. Open the Ollama app or run: ollama serve")
        events = []
        let (crashed, _) = try await failingTurn(.ndjson(NDJSON.chunk("click #1\n") + #"{"error":"model runner has unexpectedly stopped"}"# + "\n"))
        XCTAssertEqual(crashed, "Ollama couldn't run qwen3.6:27b-q4_K_M. Details: model runner has unexpectedly stopped")
    }

    func testOllamaCompactsOlderScreens() async throws {
        config = ModelPreset.ollama.makeConfig(systemPrompt: "SYS")
        let canvas = Canvas(displayFrame: CGRect(x: 0, y: 0, width: 1280, height: 800), size: CGSize(width: 1280, height: 800))
        let elements = (1...40).map {
            UIElementInfo(id: $0, role: "AXButton", label: "Button \($0)", frame: CGRect(x: 10, y: 18 * $0, width: 40, height: 16))
        }
        let screen = ObservationFormatter.format(ScreenObservation(appName: "Safari", canvas: canvas, elements: elements))
        server.enqueueChat(.ndjson(NDJSON.reply(["click #3\nlook\n"])), .ndjson(NDJSON.reply(["done"])))
        let session = makeSession()
        try session.send(text: TurnMessage.task("open apple.com", observation: screen), imageJPEG: nil, priority: nil)
        await waitForResults(1)
        try session.send(text: TurnMessage.continuation(observation: screen), imageJPEG: nil, priority: nil)
        await waitForResults(2)
        let messages = server.chatRequests[1].messages
        XCTAssertEqual(messages.map { $0["role"] as? String }, ["system", "user", "assistant", "user"])
        let older = try XCTUnwrap(messages[1]["content"] as? String)
        XCTAssertFalse(older.contains("#12 button"))
        XCTAssertTrue(older.contains(HTTPModelHistory.omittedElementsNote))
        XCTAssertTrue(older.hasSuffix("<user>open apple.com</user>"), "the user's instruction survives")
        let latest = try XCTUnwrap(messages[3]["content"] as? String)
        XCTAssertTrue(latest.contains("#12 button"), "the newest screen is complete")
    }

    // MARK: Settings helpers

    func testTestConnection() async throws {
        let config = try XCTUnwrap(self.config)
        server.enqueueChat(.sse(SSE.reply(["ready"])))
        let ok = await HTTPModelSession.testConnection(config, urlSession: urlSession)
        XCTAssertTrue(ok.ok, ok.message)
        XCTAssertNotNil(ok.firstTokenMs)
        XCTAssertNotNil(ok.totalMs)
        XCTAssertTrue(ok.message.hasPrefix("Connected to MiniMax (DeepSeek-Flash). First token in "), ok.message)
        let request = try XCTUnwrap(server.chatRequests.first)
        XCTAssertEqual(request.json["thinking"] as? [String: String], ["type": "disabled"])
        XCTAssertEqual(request.json["max_tokens"] as? Int, 64)
        XCTAssertEqual(request.messages.count, 1)

        server.enqueueChat(.json(status: 401, #"{"type":"error","error":{"type":"authentication_error","message":"invalid"}}"#))
        let denied = await HTTPModelSession.testConnection(config, urlSession: urlSession)
        XCTAssertFalse(denied.ok)
        XCTAssertEqual(denied.message, "MiniMax rejected the API key (invalid api key). Check it in Freefall Settings.")

        var noKey = config
        noKey.apiKey = ""
        let missing = await HTTPModelSession.testConnection(noKey, urlSession: urlSession)
        XCTAssertFalse(missing.ok)
        XCTAssertEqual(missing.message, "Add your MiniMax API key in Freefall Settings.")
        XCTAssertEqual(server.chatRequests.count, 2, "no request without a key")

        let ollama = ModelPreset.ollama.makeConfig(systemPrompt: "S")
        server.enqueueChat(.failure(.cannotConnectToHost))
        let down = await HTTPModelSession.testConnection(ollama, urlSession: urlSession)
        XCTAssertFalse(down.ok)
        XCTAssertEqual(down.message, "Ollama isn't running. Open the Ollama app or run: ollama serve")
    }

    func testOllamaModels() async throws {
        server.setTags(#"{"models":[{"name":"qwen3.6:27b-q4_K_M","model":"qwen3.6:27b-q4_K_M","size":1},{"model":"llama4:8b"}]}"#)
        let models = await HTTPModelSession.ollamaModels(baseURL: URL(string: "http://localhost:11434/v1/")!, urlSession: urlSession)
        XCTAssertEqual(models, ["qwen3.6:27b-q4_K_M", "llama4:8b"])
        XCTAssertEqual(server.requests.last?.url.absoluteString, "http://localhost:11434/api/tags")
        server.answerEverything(with: .failure(.cannotConnectToHost))
        let none = await HTTPModelSession.ollamaModels(baseURL: URL(string: "http://localhost:11434")!, urlSession: urlSession)
        XCTAssertEqual(none, [])
    }

    // MARK: Driving the real AgentController

    private func click(_ id: Int) -> Action { .click(.element(id), button: .left, count: 1, modifiers: []) }

    private func makeController(_ session: HTTPModelSession) -> (AgentController, MockExecutor, MockUI) {
        let executor = MockExecutor()
        let ui = MockUI()
        let settings = AgentSettings(screenshotPolicy: .auto, settleDelayMs: 0, sparseElementThreshold: 5, instantCommands: false)
        let controller = AgentController(session: session, perception: MockPerception(), executor: executor, ui: ui,
                                         settings: { settings })
        return (controller, executor, ui)
    }

    func testAgentControllerRunsCommandsAsTheyStream() async throws {
        let gate = StubGate()
        server.enqueueChat(.sse(SSE.start() + SSE.textBlockStart() + SSE.text("click #3\nlo"), then: gate,
                                SSE.text("ok\n") + SSE.blockStop() + SSE.end()),
                           .sse(SSE.reply(["done"])))
        let session = makeSession(recordEvents: false)
        let (controller, executor, ui) = makeController(session)
        controller.submit("open safari", source: .typed)
        await waitUntil("streamed click") { executor.enqueued.count == 1 }
        XCTAssertEqual(executor.enqueued, [click(3)], "the click runs while the model is still streaming")
        XCTAssertEqual(controller.phase, .acting)
        XCTAssertEqual(server.chatRequests.count, 1)

        gate.open()
        await waitUntil("idle") { controller.phase == .idle }
        XCTAssertEqual(executor.performed, [click(3)])
        XCTAssertEqual(server.chatRequests.count, 2)
        let messages = server.chatRequests[1].messages
        XCTAssertEqual(messages.map { $0["role"] as? String }, ["user", "assistant", "user"])
        let task = try XCTUnwrap(texts(messages[0]).first)
        XCTAssertTrue(task.hasPrefix("<screen"))
        XCTAssertTrue(task.hasSuffix("<user>open safari</user>"))
        XCTAssertEqual(texts(messages[1]), ["click #3\nlook\n"])
        XCTAssertTrue(texts(messages[2]).first?.hasSuffix("Continue the task. Reply with commands only.") ?? false)
        XCTAssertTrue(ui.errors.isEmpty, "\(ui.errors)")
        XCTAssertNotNil(ui.metrics.first?.firstActionMs, "the first turn ran a command")
    }

    func testAgentControllerShowsTheBackendsErrorMessage() async throws {
        config = ModelPreset.ollama.makeConfig(systemPrompt: "SYS")
        server.enqueueChat(.failure(.cannotConnectToHost))
        let (controller, _, ui) = makeController(makeSession(recordEvents: false))
        controller.submit("open safari", source: .typed)
        await waitUntil("error") { if case .error = controller.phase { return true } else { return false } }
        XCTAssertEqual(ui.errors, ["Ollama isn't running. Open the Ollama app or run: ollama serve"])
    }

    func testAgentControllerSteerIsSentAsSoonAsTheInterruptedResultArrives() async throws {
        let gate = StubGate()
        server.enqueueChat(.sse(SSE.start() + SSE.textBlockStart() + SSE.text("click #1\n"), then: gate,
                                SSE.text("click #2\n") + SSE.blockStop() + SSE.end()),
                           .sse(SSE.reply(["done"])))
        let session = makeSession(recordEvents: false)
        let (controller, executor, _) = makeController(session)
        controller.steerResultTimeout = .seconds(10)
        controller.submit("open safari", source: .typed)
        await waitUntil { executor.enqueued.count == 1 }
        let steeredAt = Date()
        controller.submit("actually open mail", source: .typed)
        await waitUntil("steer request") { self.server.chatRequests.count == 2 }
        XCTAssertLessThan(Date().timeIntervalSince(steeredAt), 2, "sent on the interrupted turn's result, not the timeout")
        let messages = server.chatRequests[1].messages
        XCTAssertEqual(messages.map { $0["role"] as? String }, ["user", "assistant", "user"])
        XCTAssertEqual(texts(messages[1]), ["click #1\n"])
        XCTAssertTrue(texts(messages[2]).first?.hasSuffix("<user>actually open mail</user>") ?? false)
        await waitUntil("idle") { controller.phase == .idle }
        gate.open()
        await settle(60)
        XCTAssertEqual(executor.enqueued, [click(1)], "nothing from the interrupted turn runs after the steer")
    }
}
