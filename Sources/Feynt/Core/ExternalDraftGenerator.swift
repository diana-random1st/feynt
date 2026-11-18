import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

/// Speculative decoding with a separate autoregressive draft model (NVIDIA's
/// Qwen3.5-4B-Qwen3.8-27B-Draft) on a hybrid Qwen3.5-family target.
///
/// The library's `SpeculativeTokenIterator` needs trimmable caches and refuses these
/// models outright: their gated-DeltaNet layers keep a recurrent state, not rows. Both
/// sides are rolled back here the way the DFlash loop does it, without re-running
/// anything: the target verifies `[pending] + drafts` in one forward with the round's
/// recurrence captured (``rollbackGatedDeltaRound``), and the draft, which advances one
/// token per forward, is restored from a snapshot taken after each of its steps - the
/// arrays are immutable, so a snapshot is a handful of references.
///
/// Greedy: a draft is accepted while it equals the target's argmax, so the output is the
/// target's own greedy output token for token.
final class ExternalDraftGenerator: @unchecked Sendable {
    struct Statistics {
        var tokens = 0
        var rounds = 0
        var accepted = 0
        var prefillSeconds = 0.0
        var draftSeconds = 0.0
        var verifySeconds = 0.0
        var seconds = 0.0
        var meanAccepted: Double { rounds == 0 ? 0 : Double(accepted) / Double(rounds) }
    }

    let target: any LanguageModel
    let draft: any LanguageModel
    /// Tokens the draft proposes per round.
    let draftTokens: Int
    /// Prompt tokens per prefill forward, as in the DFlash loop: one pass over a long
    /// prompt holds every position's activations and logits at once.
    let prefillStep = 2048

    init(target: any LanguageModel, draft: any LanguageModel, draftTokens: Int) {
        self.target = target
        self.draft = draft
        self.draftTokens = draftTokens
    }

    func generate(
        prompt: [Int], maximumTokens: Int, stopTokens: Set<Int>,
        isCancelled: () -> Bool = { false }, onToken: (Int) -> Void
    ) throws -> Statistics {
        precondition(!prompt.isEmpty, "an empty prompt has nothing to continue")
        var stats = Statistics()
        let start = Date()
        let targetCache = try target.newCache(parameters: nil)
        let draftCache = try draft.newCache(parameters: nil)

        let logits = prefill(target, tokens: prompt, cache: targetCache)
        _ = prefill(draft, tokens: prompt, cache: draftCache)
        var pending = argMax(logits, axis: -1).item(Int.self)
        stats.prefillSeconds = Date().timeIntervalSince(start)

        var emitted = 1
        onToken(pending)
        var stopped = stopTokens.contains(pending)
        // Tokens the draft cache still has to take before it can propose: the pending
        // token, preceded by the last draft when the previous round accepted all of them.
        var draftInput = [pending]

        while emitted < maximumTokens && !stopped && !isCancelled() {
            var mark = Date()
            // Drafting stays lazy: each step's argmax feeds the next forward as an array,
            // so nothing waits on the GPU until the verify needs the whole block.
            var snapshots: [[CacheSnapshot]] = []
            var drafts: [MLXArray] = []
            var input = MLXArray(draftInput.map { Int32($0) }).reshaped(1, draftInput.count)
            for step in 0 ..< draftTokens {
                let out = draft(LMInput.Text(tokens: input), cache: draftCache, state: nil)
                let next = argMax(out.logits[0..., -1, 0...], axis: -1).asType(.int32)
                drafts.append(next)
                snapshots.append(draftCache.map(CacheSnapshot.init))
                if step + 1 < draftTokens { input = next.reshaped(1, 1) }
            }
            let proposals = concatenated(drafts, axis: 0)
            asyncEval(proposals)
            stats.draftSeconds += Date().timeIntervalSince(mark)

            mark = Date()
            let block = concatenated([MLXArray([Int32(pending)]), proposals]).reshaped(1, draftTokens + 1)
            var state = LMOutput.State()
            state[mtpGatedDeltaCaptureFlagKey] = true
            let verified = target(LMInput.Text(tokens: block), cache: targetCache, state: state)
            let targetTokens = argMax(verified.logits[0], axis: -1).asType(.int32)
            eval(targetTokens, proposals)
            let predicted = targetTokens.asArray(Int32.self).map(Int.init)
            let proposed = proposals.asArray(Int32.self).map(Int.init)
            stats.verifySeconds += Date().timeIntervalSince(mark)

            var accepted = 0
            while accepted < draftTokens, proposed[accepted] == predicted[accepted] { accepted += 1 }
            stats.rounds += 1
            stats.accepted += accepted
            let committed = Array(proposed[0 ..< accepted]) + [predicted[accepted]]

            for token in committed {
                emitted += 1
                onToken(token)
                if stopTokens.contains(token) { stopped = true; break }
                if emitted >= maximumTokens { break }
            }
            if stopped || emitted >= maximumTokens { break }

            // The target keeps [pending] + the accepted drafts; the bonus token becomes the
            // next round's pending one.
            rollbackGatedDeltaRound(
                cache: targetCache, captures: verified.state?[mtpGatedDeltaCapturesKey] ?? [],
                width: draftTokens + 1, keep: accepted + 1)
            // The draft cache holds [pending] + drafts[0 ..< draftTokens - 1]: snapshot `i`
            // is the state after drafts[0 ..< i]. All accepted means the last draft was
            // never fed, so it goes in ahead of the new pending token.
            if accepted < draftTokens {
                for (entry, snapshot) in zip(draftCache, snapshots[accepted]) { snapshot.restore(entry) }
                draftInput = [committed.last!]
            } else {
                draftInput = [proposed[draftTokens - 1], committed.last!]
            }
            pending = committed.last!
        }
        stats.tokens = emitted
        stats.seconds = Date().timeIntervalSince(start)
        return stats
    }

    /// Runs `tokens` through `model` in slices and returns the last position's logits.
    private func prefill(_ model: any LanguageModel, tokens: [Int], cache: [KVCache]) -> MLXArray {
        var last = MLXArray(0)
        var index = 0
        while index < tokens.count {
            let end = min(index + prefillStep, tokens.count)
            let slice = MLXArray(tokens[index ..< end].map { Int32($0) }).reshaped(1, end - index)
            let out = model(LMInput.Text(tokens: slice), cache: cache, state: nil)
            last = out.logits[0, -1]
            eval(last)
            eval(cache.flatMap { $0.innerState() })
            index = end
        }
        return last
    }
}

/// One cache entry as it stood after a draft step. Attention rows are position-local, so
/// their entry only needs its length; a recurrent entry needs its arrays.
private struct CacheSnapshot {
    let offset: Int
    let arrays: [MLXArray]?

    init(_ cache: any KVCache) {
        offset = cache.offset
        arrays = (cache as? ArraysCache)?.state
    }

    func restore(_ cache: any KVCache) {
        if let recurrent = cache as? ArraysCache, let arrays {
            recurrent.state = arrays
            recurrent.offset = offset
        } else if cache.offset > offset {
            cache.trim(cache.offset - offset)
        }
    }
}

extension ExternalDraftGenerator {
    /// Loads a Qwen3.5-text draft straight from its Hugging Face checkpoint and quantises it.
    ///
    /// NVIDIA publishes the draft in the multimodal checkpoint's layout
    /// (`model.language_model.*`) under a text-only config (`qwen3_5_text`). The library's
    /// text model only renames that prefix for the multimodal wrapper, so the generic
    /// loader fails on `model.embed_tokens`; the keys are mapped here instead of carrying a
    /// renamed 8 GB copy. The weights are bf16 as published; four bits keep 2.4 of the
    /// 8.4 GB resident, and the target re-checks every drafted token, so the draft's
    /// precision only moves the acceptance, never the output.
    static func loadDraft(directory: URL, bits: Int = 4) throws -> Qwen35TextModel {
        let config = try JSONDecoder().decode(
            Qwen35TextConfiguration.self, from: Data(contentsOf: directory.appending(component: "config.json")))
        let model = Qwen35TextModel(config)
        var weights: [String: MLXArray] = [:]
        let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }
        for file in files {
            for (key, value) in try loadArrays(url: file) {
                let renamed = key.hasPrefix("model.language_model.")
                    ? "model." + key.dropFirst("model.language_model.".count) : key
                weights[renamed] = value
            }
        }
        weights = model.sanitize(weights: weights)
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.noUnusedKeys])
        if bits < 16 { quantize(model: model, groupSize: 64, bits: bits) }
        eval(model.parameters())
        return model
    }
}
