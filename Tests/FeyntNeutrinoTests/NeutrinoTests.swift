import Foundation
import Testing
@testable import FeyntNeutrino

/// A tokenizer whose words are single bytes, plus "ab" and "abc".
private func tokenizer() throws -> NeutrinoTokenizer {
    var vocabulary: [String: Int] = ["ab": 256, "abc": 257]
    var next: UInt32 = 256
    for byte in 0 ..< 256 {
        let printable = (33...126).contains(byte) || (161...172).contains(byte) || (174...255).contains(byte)
        vocabulary[String(Unicode.Scalar(printable ? UInt32(byte) : next)!)] = byte
        if !printable { next += 1 }
    }
    let control: [String: Int] = [
        "<|message_model|>": 200_001, "<|content_text|>": 200_004, "<|content_thinking|>": 200_008,
        "<|end_message|>": 200_010, "<|content_xml|>": 200_020, "<|content_invoke_tool_json|>": 200_021,
    ]
    let root: [String: Any] = [
        "model": ["vocab": vocabulary],
        "added_tokens": control.map { ["content": $0.key, "id": $0.value] },
        "pre_tokenizer": ["pretokenizers": [["pattern": ["Regex": #"\s+|\S+"#]]]],
    ]
    let file = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try JSONSerialization.data(withJSONObject: root).write(to: file)
    defer { try? FileManager.default.removeItem(at: file) }
    return try NeutrinoTokenizer(file: file)
}

private func reply(_ tokens: [Int32], _ tokenizer: NeutrinoTokenizer) -> [NeutrinoEvent] {
    var parser = NeutrinoReply(tokenizer: tokenizer, promptEnd: nil)
    return tokens.flatMap { parser.consume($0) } + parser.finish()
}

@Suite struct NeutrinoTokenizerTests {
    @Test func joinsTheLowestTokenFirst() throws {
        #expect(try tokenizer().encode("abc abd") == [257, 32, 256, 100])
    }

    @Test func aControlTokenInTextStaysText() throws {
        let ids = try tokenizer().encode("<|end_message|>")
        #expect(ids.allSatisfy { $0 < NeutrinoToken.firstControl })
    }

    @Test func neverEmitsHalfACharacter() {
        var stream = UTF8Stream()
        var pieces: [String] = []
        for byte in "я🙂".utf8 { pieces.append(stream.consume([byte])) }
        #expect(pieces == ["", "я", "", "", "", "🙂"])
        #expect(stream.finish().isEmpty)
    }
}

@Suite struct NeutrinoPromptTests {
    @Test func theFixedPartEndsBeforeTheConversation() throws {
        let tokenizer = try tokenizer()
        let system = NeutrinoMessage(role: .system, content: "abc")
        let tools = #"[{"type":"function","function":{"name":"f","parameters":{}}}]"#
        func prompt(_ text: String) -> NeutrinoPrompt {
            NeutrinoPrompt(
                messages: [system, .init(role: .user, content: text)], toolsJSON: tools, effort: .medium,
                tokenizer: tokenizer)
        }
        let one = prompt("a"), two = prompt("b")
        #expect(one.fixedPrefix > 0)
        #expect(one.tokens.prefix(one.fixedPrefix) == two.tokens.prefix(two.fixedPrefix))
        #expect(one.tokens != two.tokens)
    }

    @Test func aFollowUpContinuesTheHistory() throws {
        let tokenizer = try tokenizer()
        let first: [NeutrinoMessage] = [.init(role: .user, content: "a")]
        let one = NeutrinoPrompt(messages: first, toolsJSON: nil, effort: .none, tokenizer: tokenizer)
        let two = NeutrinoPrompt(
            messages: first + [.init(role: .assistant, content: "b"), .init(role: .user, content: "c")],
            toolsJSON: nil, effort: .none, tokenizer: tokenizer)
        #expect(two.tokens.starts(with: one.tokens.prefix(one.historyEnd)))
        #expect(one.tokens.suffix(2) == [NeutrinoToken.model, NeutrinoToken.text])
    }

    @Test func pastReasoningIsWrittenBeforeTheAnswer() throws {
        let tokenizer = try tokenizer()
        func prompt(_ reasoning: String, _ content: String) -> [Int32] {
            NeutrinoPrompt(
                messages: [.init(role: .user, content: "a"), .init(role: .assistant, content: content, reasoning: reasoning)],
                toolsJSON: nil, effort: .low, tokenizer: tokenizer).tokens
        }
        let thought = [NeutrinoToken.model, NeutrinoToken.thinking] + tokenizer.encode("b") + [NeutrinoToken.endMessage]
        let said = [NeutrinoToken.model, NeutrinoToken.text] + tokenizer.encode("c") + [NeutrinoToken.endMessage]
        #expect(prompt("b", "c").suffix(thought.count + said.count + 1) == thought + said + [NeutrinoToken.endSampling])
        #expect(prompt("b", "").suffix(thought.count + 1) == thought + [NeutrinoToken.endSampling])
        #expect(prompt("", "c").contains(NeutrinoToken.thinking) == false)
    }

    @Test func toolsAreWrittenAsTheModelLearnedThem() {
        let json = #"[{"type":"function","function":{"parameters":{"type":"object","a":1.0},"name":"f","description":"d"}}]"#
        #expect(
            NeutrinoPrompt.toolDeclarations(json)
                == #"[{"description":"d","name":"f","parameters":{"a":1.0,"type":"object"},"type":"function"}]"#)
    }
}

@Suite struct NeutrinoReplyTests {
    @Test func separatesReasoningFromTheAnswer() throws {
        let tokenizer = try tokenizer()
        let events = reply(
            [NeutrinoToken.model, NeutrinoToken.thinking] + tokenizer.encode("ab") + [NeutrinoToken.endMessage]
                + [NeutrinoToken.model, NeutrinoToken.text] + tokenizer.encode("d") + [NeutrinoToken.endMessage],
            tokenizer)
        #expect(events == [.reasoning("ab"), .text("d")])
    }

    @Test func readsAToolCall() throws {
        let tokenizer = try tokenizer()
        let events = reply(
            [NeutrinoToken.model] + tokenizer.encode("f") + [tokenizer.toolCallContent]
                + tokenizer.encode(#"{"name":"f","args":{"b":[1,"x"]}}"#) + [NeutrinoToken.endMessage], tokenizer)
        guard case .toolCall(let call)? = events.first, events.count == 1 else {
            Issue.record("no call in \(events)")
            return
        }
        #expect(call.name == "f")
        #expect(NeutrinoJSON(parsing: call.argumentsJSON) == NeutrinoJSON(parsing: #"{"b":[1,"x"]}"#))
    }

    @Test func noticesALoop() {
        var watch = RepeatWatch()
        for index in Int32(0) ..< 200 { watch.feed(index, "w\(index) ") }
        let before = watch.isLooping()
        #expect(!before)
        for index in Int32(0) ..< 40 { watch.feed(index % 8, "x\(index % 8) ") }
        let after = watch.isLooping()
        #expect(after)
    }

    @Test func reasoningIsClosedWhenItsBudgetIsSpent() throws {
        let tokenizer = try tokenizer()
        var options = NeutrinoOptions()
        options.thinkingBudget = 4
        let prompt = NeutrinoPrompt(
            messages: [.init(role: .user, content: "a")], toolsJSON: nil, effort: .low, tokenizer: tokenizer)
        var guide = ThinkingGuide(prompt: prompt, options: options, tokenizer: tokenizer)
        for token in [NeutrinoToken.model, NeutrinoToken.thinking, 97, 98] { guide.observe(token) }
        #expect(guide.isForcing)
        var closing: [Int32] = []
        while let forced = guide.takeForced() { if !forced.isHidden { closing.append(forced.token) } }
        #expect(closing == [NeutrinoToken.endMessage, NeutrinoToken.model, NeutrinoToken.text])
    }
}

@Suite struct NeutrinoDraftTests {
    @Test func greedyKeepsWhatTheModelWouldHaveSaid() {
        let draft = Draft(source: .context, tokens: [1, 2, 3, 4])
        let (emitted, path) = draft.acceptGreedy(argmax: [2, 3, 9, 5])
        #expect(emitted == [2, 3, 9])
        #expect(path == [0, 1, 2])
    }

    @Test func greedyFollowsTheRightSibling() {
        var draft = Draft(source: .head, tokens: [1, 2, 3, 4])
        draft.parents = [-1, 0, 0, 2]
        let (emitted, path) = draft.acceptGreedy(argmax: [3, 0, 4, 7])
        #expect(emitted == [3, 4, 7])
        #expect(path == [0, 2, 3])
    }

    /// Whatever is drafted, sampled replies must follow the model's own distribution.
    @Test func samplingIsNotBentByTheDraft() {
        var logits = [Float](repeating: -100, count: NeutrinoToken.vocabulary * 2)
        logits[5] = log(0.7)
        logits[6] = log(0.3)
        logits[NeutrinoToken.vocabulary + 9] = 1
        let draft = Draft(source: .context, tokens: [1, 6])
        let sampling = Sampling(temperature: 1, topP: 1)
        let rounds = 300
        let hits = (0 ..< rounds).count { _ in draft.acceptSampled(logits: logits, sampling: sampling).emitted[0] == 6 }
        #expect(abs(Double(hits) / Double(rounds) - 0.3) < 0.12)
    }

    @Test func proposesWhatFollowedTheSameWordsBefore() {
        var drafter = ContextDrafter()
        let passage: [Int32] = [11, 12, 13, 14, 15, 16, 17, 18]
        drafter.reset(passage + [50] + passage.prefix(5))
        #expect(drafter.match(last: 16, limit: 8).tokens.first == 17)
        #expect(drafter.match(last: 99, limit: 8).tokens.isEmpty)
    }
}
