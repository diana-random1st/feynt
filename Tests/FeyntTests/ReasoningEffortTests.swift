import Foundation
import Testing

@testable import Feynt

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
