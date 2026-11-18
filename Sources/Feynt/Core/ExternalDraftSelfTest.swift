import DFlashKit
import Darwin
import Foundation
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXNN
import HuggingFace
import Tokenizers

/// `Feynt --generate <id> <prompt> --external-draft <dir> [--draft-tokens K] [--draft-bits B]
/// [--max-tokens N]`: one greedy answer with a separate draft model, for comparing it with
/// the DFlash drafter on the same target. `--draft-tokens 0` runs the target alone, the
/// reference the speculative output has to equal token for token.
@MainActor func externalDraftSelfTest(spec: ModelSpec, prompt: String, draftDirectory: URL) async {
    let args = CommandLine.arguments
    func int(_ flag: String, _ fallback: Int) -> Int {
        args.firstIndex(of: flag).flatMap { args.count > $0 + 1 ? Int(args[$0 + 1]) : nil } ?? fallback
    }
    let draftTokens = int("--draft-tokens", 5)
    let bits = int("--draft-bits", 4)
    let maxTokens = int("--max-tokens", 256)
    guard let targetDirectory = ModelResolver.installedLocation(for: spec) else {
        print("\(spec.repo) is not installed"); exit(2)
    }
    do {
        let started = Date()
        let context = try await LLMModelFactory.shared.load(
            from: targetDirectory, using: #huggingFaceTokenizerLoader())
        guard let target = context.model as? Qwen35TextModel ?? (context.model as? Qwen35Model)?.languageModel
        else { print("target \(type(of: context.model)) is not Qwen3.5-family"); exit(2) }
        // The verify width is a handful of rows, where MLX's quantized matmul is slow; the
        // DFlash loop swaps in its small-M kernel for exactly this, and so does this one
        // unless `--no-small-m` asks for the stock op.
        if !args.contains("--no-small-m") {
            print("small-M kernel on \(enableSmallMQuantizedMatmul(in: target)) layers")
        }
        // `--adapter <dir>`: a PEFT LoRA on top, after the kernel swap (see LoRAAdapter).
        if let index = args.firstIndex(of: "--adapter"), args.count > index + 1 {
            let count = try LoRAAdapter.apply(
                directory: URL(fileURLWithPath: args[index + 1]), to: target,
                renaming: (from: "model.language_model.", to: "model."))
            print("adapter on \(count) layers")
        }
        var draft: (any LanguageModel)?
        if draftTokens > 0 {
            draft = try ExternalDraftGenerator.loadDraft(directory: draftDirectory, bits: bits)
        }
        print(String(format: "loaded in %.1fs, MLX active %.2f GB", Date().timeIntervalSince(started),
                     Double(MLX.Memory.activeMemory) / 1e9))

        let input = try await context.processor.prepare(input: UserInput(
            chat: [.user(prompt)], additionalContext: ["enable_thinking": false]))
        let promptTokens = input.text.tokens.asArray(Int.self)
        var stops = context.configuration.eosTokenIds
        if let eos = context.tokenizer.eosTokenId { stops.insert(eos) }
        var tokens: [Int] = []
        let t0 = Date()
        var rounds = 0, accepted = 0.0
        if let draft {
            let generator = ExternalDraftGenerator(target: target, draft: draft, draftTokens: draftTokens)
            let stats = try generator.generate(prompt: promptTokens, maximumTokens: maxTokens, stopTokens: stops) {
                tokens.append($0)
            }
            rounds = stats.rounds
            accepted = stats.meanAccepted
            let decode = stats.seconds - stats.prefillSeconds
            print(String(format: "--- %d tokens · %.1f tok/s decode · prefill %.2fs · %d rounds · %.2f accepted/round · draft %.2fs verify %.2fs ---",
                         stats.tokens, Double(stats.tokens - 1) / decode, stats.prefillSeconds, rounds, accepted,
                         stats.draftSeconds, stats.verifySeconds))
        } else {
            let cache = try target.newCache(parameters: nil)
            var out = target(LMInput.Text(tokens: MLXArray(promptTokens.map { Int32($0) }).reshaped(1, -1)),
                             cache: cache, state: nil)
            var next = argMax(out.logits[0, -1], axis: -1).item(Int.self)
            let t1 = Date()
            tokens.append(next)
            while tokens.count < maxTokens, !stops.contains(next) {
                out = target(LMInput.Text(tokens: MLXArray([Int32(next)]).reshaped(1, 1)), cache: cache, state: nil)
                next = argMax(out.logits[0, -1], axis: -1).item(Int.self)
                tokens.append(next)
            }
            print(String(format: "--- %d tokens · %.1f tok/s plain · prefill %.2fs ---", tokens.count,
                         Double(tokens.count - 1) / Date().timeIntervalSince(t1), t1.timeIntervalSince(t0)))
        }
        print("--- answer ---")
        print(context.tokenizer.decode(tokenIds: tokens))
        print(String(format: "--- MLX peak %.2f GB ---", Double(MLX.Memory.peakMemory) / 1e9))
        print("TOKENS " + tokens.map(String.init).joined(separator: ","))
        exit(0)
    } catch {
        print("external draft failed: \(error)"); exit(1)
    }
}
