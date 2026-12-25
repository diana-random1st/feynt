import Foundation

public struct NeutrinoToolCall: Sendable, Equatable {
    public var name: String
    public var argumentsJSON: String
}

public enum NeutrinoEvent: Sendable, Equatable {
    case text(String)
    case reasoning(String)
    case toolCall(NeutrinoToolCall)
}

/// Splits the reply into text, reasoning and tool calls by its control tokens. Working on
/// tokens rather than on text, it cannot mistake a quoted marker for a real one.
struct NeutrinoReply {
    private enum Part { case header, text, reasoning, call, skipped }

    private let tokenizer: NeutrinoTokenizer
    private var part: Part
    private var stream = UTF8Stream()
    private var name: [UInt8] = []
    private var call: [UInt8] = []
    private var hasText = false
    private var needsBreak = false

    init(tokenizer: NeutrinoTokenizer, promptEnd: Int32?) {
        self.tokenizer = tokenizer
        part = promptEnd == NeutrinoToken.text ? .text : .header
    }

    mutating func consume(_ token: Int32) -> [NeutrinoEvent] {
        guard token >= NeutrinoToken.firstControl else {
            let bytes = tokenizer.bytes(of: token)
            switch part {
            case .header: name += bytes
            case .call: call += bytes
            case .text: return text(stream.consume(bytes))
            case .reasoning:
                let piece = stream.consume(bytes)
                return piece.isEmpty ? [] : [.reasoning(piece)]
            case .skipped: break
            }
            return []
        }
        switch token {
        case NeutrinoToken.text: return open(.text)
        case NeutrinoToken.thinking: return open(.reasoning)
        case tokenizer.toolCallContent: return open(.call)
        case NeutrinoToken.model, NeutrinoToken.endMessage:
            let events = finish()
            name = []
            return events
        default: return part == .header ? open(.skipped) : []
        }
    }

    private mutating func open(_ next: Part) -> [NeutrinoEvent] {
        let events = part == .header ? [] : finish()
        part = next
        needsBreak = next == .text && hasText
        return events
    }

    private mutating func text(_ piece: String) -> [NeutrinoEvent] {
        guard !piece.isEmpty else { return [] }
        hasText = true
        defer { needsBreak = false }
        return [.text(needsBreak ? "\n\n" + piece : piece)]
    }

    /// Ends the open message, also when the reply was cut in the middle of it.
    mutating func finish() -> [NeutrinoEvent] {
        defer {
            part = .header
            call = []
        }
        switch part {
        case .text: return text(stream.finish())
        case .reasoning:
            let rest = stream.finish()
            return rest.isEmpty ? [] : [.reasoning(rest)]
        case .call: return toolCall()
        case .header, .skipped: return []
        }
    }

    private mutating func toolCall() -> [NeutrinoEvent] {
        let body = String(decoding: call, as: UTF8.self)
        let header = String(decoding: name, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        guard let parsed = NeutrinoJSON(parsing: body), case .object = parsed else {
            // A call cut off by the token limit; running half of it would be worse than showing it.
            return text(body)
        }
        let called = parsed["name"]?.stringValue ?? header
        guard !called.isEmpty else { return text(body) }
        var arguments = parsed["args"] ?? parsed["arguments"] ?? .object([])
        if case .string(let nested) = arguments, let inner = NeutrinoJSON(parsing: nested) { arguments = inner }
        return [.toolCall(NeutrinoToolCall(name: called, argumentsJSON: arguments.text()))]
    }
}

/// Reasoning that goes round in circles.
struct RepeatWatch {
    private var tokens: [Int32] = []
    private var text = ""
    private var next = 48
    private var count = 0

    mutating func feed(_ token: Int32, _ piece: String) {
        tokens.append(token)
        if tokens.count > 256 { tokens.removeFirst(128) }
        text += piece
        count += 1
    }

    mutating func isLooping() -> Bool {
        if repeatsTokens() { return true }
        guard count >= next else { return false }
        next = count + 48
        if text.utf8.count > 48_000 { text = String(text.suffix(24_000)) }
        return repeatsPassage() || repeatsSentence() || repeatsNearly()
    }

    /// The newest eight tokens, four times within the last 128.
    private func repeatsTokens() -> Bool {
        guard tokens.count >= 32 else { return false }
        let window = Array(tokens.suffix(128))
        let last = window.suffix(8)
        var found = 0
        for start in 0 ... window.count - 8 where window[start ..< start + 8].elementsEqual(last) { found += 1 }
        return found >= 4
    }

    /// The end of the text is one passage of 48 to 4000 bytes, three times in a row.
    private func repeatsPassage() -> Bool {
        let bytes = Array(text.utf8.suffix(12_000))
        let count = bytes.count
        guard count >= 144 else { return false }
        for period in 48 ... min(4000, count / 3) {
            // Compared from the end, so nearly every period fails on its first byte.
            var matched = 0
            while matched < 2 * period, bytes[count - 1 - matched] == bytes[count - 1 - matched - period] { matched += 1 }
            if matched == 2 * period, bytes.suffix(period).contains(where: { $0 > 0x20 }) { return true }
        }
        return false
    }

    /// One sentence of 40 characters or more, four times.
    private func repeatsSentence() -> Bool {
        var counts: [String: Int] = [:]
        for sentence in text.split(whereSeparator: { ".!?:\n".contains($0) }) {
            let plain = sentence.split(whereSeparator: \.isWhitespace).joined(separator: " ").lowercased()
            guard plain.count >= 40 else { continue }
            counts[plain, default: 0] += 1
            if counts[plain] == 4 { return true }
        }
        return false
    }

    /// Of the last 480 words, under 45% of the eight-word runs are new.
    private func repeatsNearly() -> Bool {
        let words = Array(text.split(whereSeparator: \.isWhitespace).suffix(480))
        guard words.count == 480 else { return false }
        let runs = Set((0 ... 472).map { words[$0 ..< $0 + 8] })
        return Double(runs.count) < 0.45 * 473
    }
}

/// Keeps the reasoning within its budget: when it runs out, or goes in circles, the reply is
/// steered into the answer by tokens the model did not choose.
struct ThinkingGuide {
    private enum Phase { case before, thinking, after }

    private let budget: Int
    private let tools: Bool
    private let afterToolResult: Bool
    private let nudge: [Int32]
    private let tokenizer: NeutrinoTokenizer
    private var stream = UTF8Stream()
    private var phase: Phase
    private var watch = RepeatWatch()
    private var generated = 0
    private var cuts = 0
    /// A reasoning message opened after a cut; only the loop check applies to it.
    private var reopened = false
    private var forced: [Int32] = []
    private var hidden = 0
    /// The next token may not open another reasoning message.
    private(set) var bansThinking = false

    init(prompt: NeutrinoPrompt, options: NeutrinoOptions, tokenizer: NeutrinoTokenizer) {
        tools = options.toolsJSON != nil
        // Asked for a first tool call without reasoning, the model announces the call in
        // text instead of making it, so it gets the low budget there.
        let effort = options.effort == .none && tools && !prompt.endsWithToolResult ? .low : options.effort
        budget = options.thinkingBudget ?? effort.thinkingBudget(maxTokens: options.maxTokens)
        self.tokenizer = tokenizer
        afterToolResult = prompt.endsWithToolResult
        phase = prompt.tokens.last == NeutrinoToken.text ? .after : .before
        nudge = tokenizer.encode("\n\nTime to summarize and give the final answer.")
    }

    var isForcing: Bool { !forced.isEmpty }

    /// Tokens left before the cut; nil when no cut is due.
    var untilCut: Int? {
        guard cuts == 0, phase == .thinking || (budget == 0 && phase == .before) else { return nil }
        return max(0, budget - generated)
    }

    mutating func takeForced() -> (token: Int32, isHidden: Bool)? {
        guard !forced.isEmpty else { return nil }
        let isHidden = hidden > 0
        hidden = max(0, hidden - 1)
        return (forced.removeFirst(), isHidden)
    }

    mutating func banApplied() { bansThinking = false }

    /// Follows the reply and queues the closing tokens when the reasoning has to end.
    mutating func observe(_ token: Int32) {
        generated += 1
        switch token {
        case NeutrinoToken.thinking:
            watch = RepeatWatch()
            if cuts == 0 {
                phase = .thinking
            } else if budget == 0, cuts <= 2, !isForcing {
                cuts += 1
                forced = closing(answer: !tools)
                return
            } else {
                reopened = true
            }
        case NeutrinoToken.endMessage, NeutrinoToken.model:
            if phase == .thinking { phase = .after }
            reopened = false
        case NeutrinoToken.text, tokenizer.toolCallContent: phase = .after
        case ..<NeutrinoToken.firstControl where phase == .thinking || reopened:
            watch.feed(token, stream.consume(tokenizer.bytes(of: token)))
        default: break
        }
        guard !isForcing else { return }
        if cuts == 0, phase == .thinking {
            let spent = generated >= budget
            guard spent || watch.isLooping() else { return }
            cuts = 1
            if budget == 0 {
                forced = closing(answer: !tools)
                bansThinking = tools && afterToolResult
            } else {
                cut(answer: !tools)
                bansThinking = tools && !spent
            }
        } else if reopened, watch.isLooping() {
            reopened = false
            cuts += 1
            cut(answer: !tools || cuts > 3)
            bansThinking = tools && cuts <= 3
        }
    }

    private mutating func cut(answer: Bool) {
        forced = nudge + closing(answer: answer)
        hidden = nudge.count
    }

    /// With tools the model still chooses between a call and an answer.
    private func closing(answer: Bool) -> [Int32] {
        [NeutrinoToken.endMessage, NeutrinoToken.model] + (answer ? [NeutrinoToken.text] : [])
    }
}
