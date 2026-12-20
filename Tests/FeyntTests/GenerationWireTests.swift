import Foundation
import Testing
@testable import Feynt
@testable import FeyntAgent

@Suite struct GenerationWireTests {
    @Test func reasoningAndAnswerSurviveEveryTwoChunkSplit() {
        let text = Array("Ответ 🪁<think>рассуждение</think> найден.")

        for boundary in 0...text.count {
            var splitter = ThinkingSplitter()
            let events = splitter.consume(String(text[..<boundary]))
                + splitter.consume(String(text[boundary...]))
                + splitter.finish()

            var answer = ""
            var reasoning = ""
            for event in events {
                switch event {
                case .text(let text): answer += text
                case .reasoning(let text): reasoning += text
                default: Issue.record("Unexpected stream event at boundary \(boundary)")
                }
            }
            #expect(answer == "Ответ 🪁 найден.", "Split at character \(boundary)")
            #expect(reasoning == "рассуждение", "Split at character \(boundary)")
        }
    }

    @Test func finishingPreservesAnIncompleteTagAsText() {
        var splitter = ThinkingSplitter()
        #expect(splitter.consume("<thi").isEmpty)
        let events = splitter.finish()
        #expect(events.count == 1)
        if case .text(let fragment)? = events.first {
            #expect(fragment == "<thi")
        } else {
            Issue.record("The pending tag prefix was lost or emitted on the wrong channel")
        }
        #expect(splitter.finish().isEmpty)
    }

    @Test func requestIsDeliveredOnlyAfterTheEntireUtf8BodyArrives() throws {
        let body = Data(#"{"prompt":"ответ 🪁"}"#.utf8)
        let header = "post /v1/chat/completions HTTP/1.1\r\nContent-Type: application/json\r\n"
            + "Content-Length: \(body.count)\r\n\r\n"
        let wire = Data(header.utf8) + body

        for delivered in 0..<wire.count {
            #expect(HTTPServer.parse(Data(wire.prefix(delivered))) == nil,
                    "Request arrived early after \(delivered) bytes")
        }
        let request = try #require(HTTPServer.parse(wire))
        #expect(request.method == "POST")
        #expect(request.path == "/v1/chat/completions")
        #expect(request.headers["content-type"] == "application/json")
        #expect(request.body == body)
    }

    @Test func throughputIsWeightedByDecodeTimeAcrossRequests() {
        var metrics = APIMetrics()
        #expect(metrics.meanDecodeTokensPerSecond == 0)
        #expect(metrics.meanAcceptLength == 0)

        metrics.record(GenerationStats(tokensPerSecond: 10, generatedTokens: 10, promptTokens: 20))
        metrics.record(GenerationStats(
            tokensPerSecond: 15, generatedTokens: 30, promptTokens: 40, acceptedPerStep: 3
        ))

        #expect(metrics.promptTokens == 60)
        #expect(metrics.completionTokens == 40)
        #expect(metrics.meanDecodeTokensPerSecond == 40.0 / 3)
        #expect(metrics.meanAcceptLength == 3)
    }

    @Test @MainActor func activeTasksSurviveRegistryEviction() {
        let registry = A2ARegistry()
        for index in 0...200 {
            registry.store(A2ATaskRecord(
                id: "task-\(index)",
                contextId: "conversation",
                state: index == 0 ? "TASK_STATE_WORKING" : "TASK_STATE_COMPLETED",
                statusMessage: nil,
                answer: nil,
                history: [],
                updated: Date(timeIntervalSince1970: Double(index))
            ))
        }

        #expect(registry.tasks.count == 200)
        #expect(registry.tasks["task-0"]?.isTerminal == false)
        #expect(registry.tasks["task-1"] == nil)
        #expect(registry.tasks["task-200"]?.isTerminal == true)
    }

    @Test @MainActor func updatingAConversationRefreshesItsRetention() {
        let registry = A2ARegistry()
        for index in 0..<50 {
            registry.remember([], in: "conversation-\(index)")
        }
        let latest = EngineTurn(role: .user, content: "Продолжим?")
        registry.remember([latest], in: "conversation-0")
        registry.remember([], in: "conversation-50")

        #expect(registry.contexts.count == 50)
        #expect(registry.contexts["conversation-0"] == [latest])
        #expect(registry.contexts["conversation-1"] == nil)
        #expect(registry.contexts["conversation-50"] == [])
    }
}
