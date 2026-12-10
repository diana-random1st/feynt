import Foundation
import Testing

@testable import Feynt
@testable import FeyntInference

@Suite struct ReasoningEffortTests {
    @Test func openAIEffortsMapToTheTemplatesLevels() {
        #expect(GenerationOptions.effort("low") == "low")
        #expect(GenerationOptions.effort("medium") == "high")
        #expect(GenerationOptions.effort("HIGH") == "high")
        #expect(GenerationOptions.effort("xhigh") == "xhigh")
        #expect(GenerationOptions.effort("none") == "off")
        #expect(GenerationOptions.effort("minimal") == "off")
        #expect(GenerationOptions.effort("enormous") == nil)
        #expect(GenerationOptions.effort(nil) == nil)
    }

    /// Qwen4's template ends the prompt with `<think>`, so only the closing tag arrives.
    @Test func aReplyToAPromptThatOpenedTheThinkBlockStartsAsReasoning() {
        func parts(_ events: [EngineEvent]) -> (reasoning: String, text: String) {
            var reasoning = ""
            var text = ""
            for event in events {
                if case .reasoning(let chunk) = event { reasoning += chunk }
                if case .text(let chunk) = event { text += chunk }
            }
            return (reasoning, text)
        }
        var opened = ThinkingSplitter(promptTail: "<|im_start|>assistant\n<think>\n")
        let first = parts(opened.consume("17*23 = 391.</thi") + opened.consume("nk>391") + opened.finish())
        #expect(first.reasoning == "17*23 = 391." && first.text == "391")
        // Thinking off: the template closes the block itself and the reply is the answer.
        var closed = ThinkingSplitter(promptTail: "<|im_start|>assistant\n<think></think>")
        let second = parts(closed.consume("391") + closed.finish())
        #expect(second.reasoning.isEmpty && second.text == "391")
        // A model that opens the block itself still works.
        var own = ThinkingSplitter(promptTail: "<|im_start|>assistant\n")
        let third = parts(own.consume("<think>hm</think>391") + own.finish())
        #expect(third.reasoning == "hm" && third.text == "391")
    }

    /// Qwen4's template raises on `enable_thinking=false` with an effort beside it.
    @Test func theEffortReachesTheTemplateOnlyWithThinkingOn() {
        var options = GenerationOptions()
        options.reasoningEffort = "low"
        let on = options.thinkingContext(true)
        #expect(on["enable_thinking"] as? Bool == true && on["reasoning_effort"] as? String == "low")
        let off = options.thinkingContext(false)
        #expect(off["enable_thinking"] as? Bool == false && off["reasoning_effort"] == nil)
        let plain = GenerationOptions().thinkingContext(true)
        #expect(plain["enable_thinking"] as? Bool == true && plain["reasoning_effort"] == nil)
    }
}
