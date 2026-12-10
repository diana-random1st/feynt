import Foundation
import MLXLMCommon

/// Turns a model's decoded text into engine events: reasoning, answer text and tool calls.
///
/// Reasoning is split off first and only the answer is searched for tool calls. The other
/// way round - calls first, as it was - a call the model merely considers inside its
/// `<think>` block was parsed and run as if it had made it.
package struct ReplyRouter {
    private var splitter: ThinkingSplitter
    private let toolCalls: ToolCallProcessor
    private let log: (String) -> Void
    private var finished = false

    package init(
        promptTail: String, format: ToolCallFormat, tools: [[String: any Sendable]]?,
        log: @escaping (String) -> Void
    ) {
        splitter = ThinkingSplitter(promptTail: promptTail)
        toolCalls = ToolCallProcessor(format: format, tools: tools)
        self.log = log
    }

    package mutating func consume(_ chunk: String) -> [EngineEvent] {
        route(splitter.consume(chunk))
    }

    /// What is still held when the stream ends. A call framed by EOS is complete only now.
    package mutating func finish() -> [EngineEvent] {
        guard !finished else { return [] }
        finished = true
        return route(splitter.finish()) + events(from: toolCalls.processEOSOutputs())
    }

    private func route(_ parts: [EngineEvent]) -> [EngineEvent] {
        var result: [EngineEvent] = []
        for part in parts {
            if case .text(let text) = part {
                result += events(from: toolCalls.processChunkOutputs(text))
            } else {
                result.append(part)
            }
        }
        return result
    }

    /// A tool-call-shaped output that did not parse is logged rather than leaked: as text it
    /// is protocol noise, as a call a lie.
    private func events(from outputs: [ToolCallProcessor.Output]) -> [EngineEvent] {
        var result: [EngineEvent] = []
        for output in outputs {
            switch output {
            case .response(let text): if !text.isEmpty { result.append(.text(text)) }
            case .toolCall(let call): result.append(.toolCall(ToolBridge.engineCall(from: call)))
            case .rejectedToolCall(let rejected): log("rejected tool call: \(rejected)")
            }
        }
        return result
    }
}
