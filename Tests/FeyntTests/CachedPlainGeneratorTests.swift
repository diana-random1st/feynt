import DFlashKit
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Metal
import Testing

@testable import Feynt

/// The iterator forwards the next token before handing over the current one.
private final class CountingModel: Module, LanguageModel {
    var cacheCreations = 0
    var forwards = 0

    func newCache(parameters: GenerateParameters?) -> [KVCache] {
        cacheCreations += 1
        return [KVCacheSimple()]
    }

    func prepare(
        _ input: LMInput, cache: [KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) -> PrepareResult {
        .tokens(input.text)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        forwards += 1
        let rows = MLXArray.zeros([1, 1, inputs.size, 1])
        _ = cache?.first?.update(keys: rows, values: rows)
        return MLXArray([Float(0), 1], [1, 1, 2])
    }
}

@Suite(.serialized) struct CachedPlainGeneratorTests {
    private let parameters = GenerateParameters(maxTokens: 2, temperature: 0)

    @Test func cancellationBeforeOrDuringPrefillSkipsTheNextSegment() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = CountingModel()
            let generator = CachedPlainGenerator(model: model, prefixCache: PrefixCache())
            for limit in 0...1 {
                let stats = try generator.generate(
                    prompt: [0, 1, 0], root: 1, checkpoints: [2], parameters: parameters,
                    stopTokens: [], isCancelled: { model.forwards >= limit },
                    onToken: { _ in Issue.record("Cancelled during prefill") })
                #expect(stats.tokens == 0)
                #expect(model.cacheCreations == limit)
                #expect(model.forwards == limit)
                #expect(generator.rootCache.count == 0)
                #expect(generator.prefixCache.count == 0)
            }
        }
    }

    @Test func cancellationWhileWaitingForATokenDiscardsIt() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = CountingModel()
            let generator = CachedPlainGenerator(model: model, prefixCache: PrefixCache())
            var tokens: [Int] = []
            let stats = try generator.generate(
                prompt: [0, 1], root: nil, checkpoints: [], parameters: parameters,
                stopTokens: [], isCancelled: { model.forwards == 3 }, onToken: { tokens.append($0) })
            #expect(model.forwards == 3)
            #expect(tokens == [1])
            #expect(stats.tokens == 1)
            #expect(generator.prefixCache.count == 0)
        }
    }

    @Test func nextRequestReusesOnlyThePromptAfterCancellation() throws {
        try Device.withDefaultDevice(.cpu) {
            let generator = CachedPlainGenerator(model: CountingModel(), prefixCache: PrefixCache())
            var cancelled = false
            let first = try generator.generate(
                prompt: [0, 1], root: 1, checkpoints: [], parameters: parameters,
                stopTokens: [], isCancelled: { cancelled }, onToken: { _ in cancelled = true })
            #expect(first.tokens == 1)
            #expect(generator.rootCache.count == 1)
            #expect(generator.prefixCache.count == 0)

            var tokens: [Int] = []
            let next = try generator.generate(
                prompt: [0, 1, 1, 0], root: 1, checkpoints: [], parameters: parameters,
                stopTokens: [], isCancelled: { false }, onToken: { tokens.append($0) })
            #expect(next.reusedPromptTokens == 1)
            #expect(tokens == [1, 1])
            #expect(generator.prefixCache.count == 1)
        }
    }

    @Test func clearFromCallbackStopsTheRequestAndDropsAllSnapshots() throws {
        try Device.withDefaultDevice(.cpu) {
            let generator = CachedPlainGenerator(model: CountingModel(), prefixCache: PrefixCache())
            let stats = try generator.generate(
                prompt: [0, 1, 0], root: 1, checkpoints: [2], parameters: parameters,
                stopTokens: [], isCancelled: { false }, onToken: { _ in generator.clear() })
            #expect(stats.tokens == 1)
            #expect(generator.rootCache.count == 0)
            #expect(generator.prefixCache.count == 0)
        }
    }

    @Test func emptyPromptEmitsNothingAndRepeatedPromptStillGenerates() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = CountingModel()
            let generator = CachedPlainGenerator(model: model, prefixCache: PrefixCache())
            let empty = try generator.generate(
                prompt: [], root: nil, checkpoints: [], parameters: parameters,
                stopTokens: [], isCancelled: { false },
                onToken: { _ in Issue.record("Empty prompt emitted a token") })
            #expect(empty.tokens == 0)
            #expect(model.forwards == 0)

            var firstTokens: [Int] = []
            let first = try generator.generate(
                prompt: [0, 1], root: nil, checkpoints: [], parameters: parameters,
                stopTokens: [], isCancelled: { false }, onToken: { firstTokens.append($0) })
            #expect(first.tokens == 2)
            #expect(firstTokens == [1, 1])

            var secondTokens: [Int] = []
            let second = try generator.generate(
                prompt: [0, 1], root: nil, checkpoints: [], parameters: parameters,
                stopTokens: [], isCancelled: { false }, onToken: { secondTokens.append($0) })
            #expect(second.tokens == 2)
            #expect(secondTokens == [1, 1])
        }
    }

    @Test func clearAndShutdownFromAnotherThreadCancelAndDrainWorkers() async throws {
        final class BlockingModel: Module, LanguageModel, @unchecked Sendable {
            let lock = NSLock()
            var forwards = 0
            let entered = DispatchSemaphore(value: 0)
            let release = DispatchSemaphore(value: 0)

            func newCache(parameters: GenerateParameters?) -> [KVCache] {
                [KVCacheSimple()]
            }

            func prepare(
                _ input: LMInput, cache: [KVCache], state: LMOutput.State?,
                prefill: PrefillParameters
            ) -> PrepareResult {
                .tokens(input.text)
            }

            func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
                lock.withLock { forwards += 1 }
                entered.signal()
                _ = release.wait(timeout: .now() + 5)
                let rows = MLXArray.zeros([1, 1, inputs.size, 1])
                _ = cache?.first?.update(keys: rows, values: rows)
                return MLXArray([Float(0), 1], [1, 1, 2])
            }
        }

        let model = BlockingModel()
        let generator = CachedPlainGenerator(model: model, prefixCache: PrefixCache())
        let finished = DispatchSemaphore(value: 0)
        var workerResult: Result<CachedPlainGenerator.Statistics, Error>?
        let worker = Thread {
            do {
                let stats = try Device.withDefaultDevice(.cpu) {
                    try generator.generate(
                        prompt: [0, 1, 0], root: 1, checkpoints: [2], parameters: self.parameters,
                        stopTokens: [], isCancelled: { false }, onToken: { _ in })
                }
                workerResult = .success(stats)
            } catch {
                workerResult = .failure(error)
            }
            finished.signal()
        }
        worker.start()
        #expect(model.entered.wait(timeout: .now() + 5) == .success)

        // Calling `clear()` from another thread must flag `.clearRequested` immediately
        // while the worker still holds `generationLock` inside `callAsFunction`.
        generator.clear()
        model.release.signal()
        #expect(finished.wait(timeout: .now() + 5) == .success)

        let stats = try workerResult?.get()
        #expect(stats?.tokens == 0)
        #expect(generator.rootCache.count == 0)
        #expect(generator.prefixCache.count == 0)

        // Now verify `shutdown()` waits for the active worker to drain and permanently rejects a
        // queued second worker so an unloaded model cannot run or repopulate snapshots.
        let activeDone = DispatchSemaphore(value: 0)
        let queuedStarted = DispatchSemaphore(value: 0)
        let queuedDone = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var queuedError: Error?
        let activeWorker = Thread {
            _ = try? Device.withDefaultDevice(.cpu) {
                try generator.generate(
                    prompt: [0, 1, 0], root: 1, checkpoints: [2], parameters: self.parameters,
                    stopTokens: [], isCancelled: { false }, onToken: { _ in })
            }
            activeDone.signal()
        }
        activeWorker.start()
        #expect(model.entered.wait(timeout: .now() + 5) == .success)

        let queuedWorker = Thread {
            queuedStarted.signal()
            do {
                _ = try Device.withDefaultDevice(.cpu) {
                    try generator.generate(
                        prompt: [0, 1, 0], root: 1, checkpoints: [2], parameters: self.parameters,
                        stopTokens: [], isCancelled: { false }, onToken: { _ in })
                }
            } catch {
                queuedError = error
            }
            queuedDone.signal()
        }
        queuedWorker.start()
        #expect(queuedStarted.wait(timeout: .now() + 5) == .success)

        let shutdownTask = Task { await generator.shutdown() }
        // `shutdown()` closes the generator before it waits on `generationLock`. Release the
        // active worker's blocked forward only once it is closed, so the queued worker
        // cannot take the lock first and run.
        let deadline = Date().addingTimeInterval(5)
        while !generator.isClosed, Date() < deadline {
            try await Task.sleep(nanoseconds: 1_000_000)
        }
        #expect(generator.isClosed)
        let forwardsDuringActive = model.lock.withLock { model.forwards }
        model.release.signal()
        await shutdownTask.value
        #expect(activeDone.wait(timeout: .now() + 5) == .success)
        #expect(queuedDone.wait(timeout: .now() + 5) == .success)
        #expect(queuedError is CancellationError)
        #expect(model.lock.withLock { model.forwards } == forwardsDuringActive)
        #expect(generator.rootCache.count == 0)
        #expect(generator.prefixCache.count == 0)
    }

    @Test func qwen4MetalPathSplitsPrefillUsesRoundsAndFallsBackOnOneTokenPrompt() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let spec = """
            {
              "model_type": "qwen4_moe_text", "hidden_size": 2048, "num_hidden_layers": 2,
              "layer_types": ["linear_attention", "full_attention"],
              "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
              "vocab_size": 512, "rms_norm_eps": 1e-06, "eos_token_id": 511,
              "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
              "partial_rotary_factor": 0.25, "full_attention_interval": 2,
              "num_experts": 8, "num_experts_per_tok": 4, "moe_intermediate_size": 512,
              "shared_expert_intermediate_size": 512,
              "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
              "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
              "hc_count": 4, "hc_lowrank": 256,
              "indexer_n_heads": 4, "indexer_head_dim": 128, "indexer_kv_heads": 1,
              "indexer_compress_ratio": 4, "indexer_budget": 2048,
              "heads_per_ngram": 8, "ngram_size": 3, "ngram_vocab_size_base": 512,
              "make_ngram_vocab_size_divisible_by": 64, "split_ngram_parts": 16,
              "ple_conv_kernel_size": 4, "ple_embed_dim": 2048, "ple_layer_ids": [1],
              "output_gate_type": "sigmoid", "hidden_act": "silu", "tie_word_embeddings": false
            }
            """
        MLXRandom.seed(31)
        let config = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: Data(spec.utf8))
        let model = Qwen4ExpModel(config)
        let bf16 = model.parameters().flattened().map { name, value in
            (name, value.dtype == .float32 ? value.asType(.bfloat16) : value)
        }
        try model.update(
            parameters: ModuleParameters.unflattened(Dictionary(uniqueKeysWithValues: bf16)),
            verify: [])
        quantize(model: model, groupSize: 64, bits: 4) { path, _ in !path.hasSuffix("mlp.gate") }
        eval(model)
        try model.prepare()

        let generator = CachedPlainGenerator(model: model, prefixCache: PrefixCache())
        let limit = GenerateParameters(maxTokens: 3, temperature: 0)

        // A 1-token prompt has 0 prefilled tokens (`held == 0`), so Metal returns `nil` and
        // `CachedPlainGenerator` falls back to MLX seamlessly.
        var oneTokenReply: [Int] = []
        let oneStats = try generator.generate(
            prompt: [7], root: nil, checkpoints: [], parameters: limit, stopTokens: [],
            isCancelled: { false }, onToken: { oneTokenReply.append($0) })
        #expect(oneStats.metal == nil)
        #expect(oneTokenReply.count == 3)

        // A multi-token prompt splits prefill across `root` and `checkpoints`, decodes on Metal
        // (using two-position rounds when the prompt repeats its tail), and stores snapshots.
        let basePrompt = [3, 4, 5, 6, 9, 10]
        let refCache = try model.newCache(parameters: nil)
        let refIter = try TokenIterator(
            input: LMInput(tokens: MLXArray(basePrompt.map { Int32($0) })), model: model,
            cache: refCache, processor: nil, sampler: ArgMaxSampler(), maxTokens: 3)
        let expected = Array(refIter)
        #expect(expected.count == 3)

        let repeatedPrompt = Array(basePrompt.suffix(4)) + expected + basePrompt
        let refCache2 = try model.newCache(parameters: nil)
        let refIter2 = try TokenIterator(
            input: LMInput(tokens: MLXArray(repeatedPrompt.map { Int32($0) })), model: model,
            cache: refCache2, processor: nil, sampler: ArgMaxSampler(), maxTokens: 3)
        let expected2 = Array(refIter2)

        generator.clear()
        var metalReply: [Int] = []
        let metalStats = try generator.generate(
            prompt: repeatedPrompt, root: 4, checkpoints: [8], parameters: limit, stopTokens: [],
            isCancelled: { false }, onToken: { metalReply.append($0) })
        #expect(metalStats.metal != nil)
        #expect((metalStats.metal?.pairs ?? 0) > 0)
        #expect(metalReply == expected2)
        #expect(generator.rootCache.count == 1)
        #expect(generator.prefixCache.count >= 2)

        // A prompt that holds its own reply after the tail it ends with, so every proposal is
        // right. The reply depends on the prompt: feed each reply back until it stays.
        func greedy(_ prompt: [Int], _ count: Int) throws -> [Int] {
            let cache = try model.newCache(parameters: nil)
            return Array(
                try TokenIterator(
                    input: LMInput(tokens: MLXArray(prompt.map { Int32($0) })), model: model,
                    cache: cache, processor: nil, sampler: ArgMaxSampler(), maxTokens: count))
        }
        var reply = expected2
        var copyPrompt = repeatedPrompt
        var settled = false
        for _ in 0 ..< 16 where !settled {
            copyPrompt = Array(basePrompt.suffix(4)) + reply + basePrompt
            let next = try greedy(copyPrompt, 3)
            settled = next == reply
            reply = next
        }
        try #require(settled && reply.count == 3 && reply[1] != reply[0])

        // The first pair is kept. The second is queued before its first input, the stop token,
        // is handed over: its second position is rolled back (`dropSecond()`), and the
        // snapshot holds the prompt and the two tokens handed over, for the next turn to reuse.
        generator.clear()
        var stoppedReply: [Int] = []
        let stoppedStats = try generator.generate(
            prompt: copyPrompt, root: nil, checkpoints: [], parameters: limit,
            stopTokens: [reply[1]], isCancelled: { false },
            onToken: { stoppedReply.append($0) })
        #expect(stoppedReply == Array(reply.prefix(2)))
        #expect(stoppedStats.metal?.pairs == 2)
        #expect(stoppedStats.metal?.kept == 1)
        #expect(stoppedStats.metal?.single == 0)
        #expect(generator.prefixCache.count >= 1)

        let continuedPrompt = copyPrompt + stoppedReply + [11]
        let expected3 = try greedy(continuedPrompt, 2)

        var continuedReply: [Int] = []
        let continuedStats = try generator.generate(
            prompt: continuedPrompt, root: nil, checkpoints: [],
            parameters: GenerateParameters(maxTokens: 2, temperature: 0), stopTokens: [],
            isCancelled: { false }, onToken: { continuedReply.append($0) })
        #expect(continuedStats.reusedPromptTokens == copyPrompt.count + 2)
        #expect(continuedReply == expected3)
    }
}
