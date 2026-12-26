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

    /// A two-layer Qwen4 with random weights, quantized as a released one is.
    private static func qwen4() throws -> (Qwen4ExpConfiguration, Qwen4ExpModel) {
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
        return (config, model)
    }

    /// Its MTP head, with random weights too: it drafts, and the target keeps next to none.
    private static func qwen4Head(_ config: Qwen4ExpConfiguration) throws -> Qwen4ExpMTPDraftModel {
        MLXRandom.seed(11)
        let head = Qwen4ExpMTPDraftModel(config)
        let bf16 = head.parameters().flattened().map { name, value in
            (name, value.dtype == .float32 ? value.asType(.bfloat16) : value)
        }
        try head.update(
            parameters: ModuleParameters.unflattened(Dictionary(uniqueKeysWithValues: bf16)),
            verify: [])
        quantize(model: head, groupSize: 64, bits: 4) { path, _ in !path.hasSuffix("mlp.gate") }
        eval(head)
        return head
    }

    @Test func qwen4MetalPathSplitsPrefillUsesRoundsAndFallsBackOnOneTokenPrompt() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let model = try Self.qwen4().1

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

    /// A conversation goes on from disk after a restart as it would have from memory: the
    /// snapshot is the same bits, the head's state included. The second turn writes only its
    /// own rows, and a new conversation starts from the system prompt on disk.
    @Test func conversationGoesOnFromDiskAfterARestart() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let (config, model) = try Self.qwen4()
        let head = try Self.qwen4Head(config)
        let root = Self.temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        func generator() throws -> CachedPlainGenerator {
            CachedPlainGenerator(
                model: model, prefixCache: PrefixCache(), drafter: head,
                disk: try SnapshotStore(root: root, label: "tiny", key: "a", minimumTokens: 8))
        }
        let limit = GenerateParameters(maxTokens: 6, temperature: 0)
        func turn(_ generator: CachedPlainGenerator, _ prompt: [Int]) throws
            -> ([Int], CachedPlainGenerator.Statistics)
        {
            var reply = [Int]()
            let statistics = try generator.generate(
                prompt: prompt, root: 600, checkpoints: [], parameters: limit, stopTokens: [],
                isCancelled: { false }, onToken: { reply.append($0) })
            return (reply, statistics)
        }

        let first = (0 ..< 900).map { ($0 * 577 + 11) % 500 }
        let before = try generator()
        let (reply, _) = try turn(before, first)
        let second = first + reply + (0 ..< 40).map { ($0 * 31 + 7) % 500 }
        let (inMemory, warm) = try turn(before, second)
        #expect(warm.reusedPromptTokens == first.count + reply.count)
        // The first turn's snapshots again, without the second's.
        before.clear()
        _ = try turn(before, first)
        await before.shutdown()
        let afterFirst = Self.sizes(root)
        #expect(afterFirst.filter { $0.key.contains(".state.") }.count == 3)

        let restarted = try generator()
        let (fromDisk, restored) = try turn(restarted, second)
        #expect(restored.reusedPromptTokens == first.count + reply.count)
        #expect((restored.metal?.drafts ?? 0) > 0)
        #expect(fromDisk == inMemory)
        await restarted.shutdown()
        let rows = Self.sizes(root).filter { $0.key.contains(".rows.") }
        let whole = afterFirst.filter { $0.key.contains(".rows.") }.values.reduce(0, +)
        let added = rows.filter { afterFirst[$0.key] == nil }.values.reduce(0, +)
        #expect(added > 0 && added < whole / 8)

        let other = Array(first.prefix(600)) + (0 ..< 300).map { ($0 * 13 + 5) % 500 }
        let (_, rooted) = try turn(try generator(), other)
        #expect(rooted.reusedPromptTokens == 600)
    }

    /// A file that was cut, and one of other weights, cost a prefill and not a wrong reply,
    /// and are gone afterwards.
    @Test func damagedAndForeignSnapshotsAreMisses() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let model = try Self.qwen4().1
        let root = Self.temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        func store(_ key: String) throws -> SnapshotStore {
            try SnapshotStore(root: root, label: "tiny", key: key, minimumTokens: 8)
        }
        let prompt = (0 ..< 700).map { ($0 * 577 + 11) % 500 }
        func turn(_ store: SnapshotStore) async throws -> ([Int], Int) {
            let generator = CachedPlainGenerator(model: model, prefixCache: PrefixCache(), disk: store)
            var reply = [Int]()
            let statistics = try generator.generate(
                prompt: prompt, root: nil, checkpoints: [],
                parameters: GenerateParameters(maxTokens: 4, temperature: 0), stopTokens: [],
                isCancelled: { false }, onToken: { reply.append($0) })
            await generator.shutdown()
            return (reply, statistics.reusedPromptTokens)
        }
        let (cold, none) = try await turn(try store("a"))
        #expect(none == 0)
        #expect(try await turn(try store("a")).1 > 0)

        // Cut both before the folder is listed and under a store that has listed it.
        for isListed in [false, true] {
            let listed = try store("a")
            for file in Self.files(root) where file.lastPathComponent.contains(".rows.") {
                let handle = try FileHandle(forWritingTo: file)
                try handle.truncate(atOffset: try handle.seekToEnd() / 2)
                try handle.close()
            }
            let (reply, reused) = try await turn(isListed ? listed : try store("a"))
            #expect(reused == 0)
            #expect(reply == cold)
            #expect(try await turn(try store("a")).1 > 0)
        }

        // Other weights under the same name: the old folder goes.
        #expect(try await turn(try store("b")).1 == 0)
        #expect(try FileManager.default.contentsOfDirectory(atPath: root.path).count == 1)

        SnapshotStore.eraseAll(root: root)
        #expect(Self.files(root).isEmpty)
    }

    /// Only the user can open the files, and the least recently used go over the limit.
    @Test func snapshotsOnDiskArePrivateAndBounded() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let model = try Self.qwen4().1
        let root = Self.temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        func run(_ seed: Int, limit: Int) async throws -> Int {
            let generator = CachedPlainGenerator(
                model: model, prefixCache: PrefixCache(),
                disk: try SnapshotStore(
                    root: root, label: "tiny", key: "a", byteLimit: limit, minimumTokens: 8))
            let statistics = try generator.generate(
                prompt: (0 ..< 700).map { ($0 * seed + 11) % 500 }, root: nil, checkpoints: [],
                parameters: GenerateParameters(maxTokens: 2, temperature: 0), stopTokens: [],
                isCancelled: { false }, onToken: { _ in })
            await generator.shutdown()
            return statistics.reusedPromptTokens
        }
        #expect(try await run(577, limit: 1 << 40) == 0)
        let one = Self.sizes(root).values.reduce(0, +)
        for file in Self.files(root) {
            let attributes = try FileManager.default.attributesOfItem(atPath: file.path)
            #expect(attributes[.posixPermissions] as? Int == 0o600)
        }
        let limit = one * 3 / 2
        #expect(try await run(331, limit: limit) == 0)
        #expect(Self.sizes(root).values.reduce(0, +) <= limit)
        #expect(try await run(331, limit: limit) > 0)
        #expect(try await run(577, limit: limit) == 0)
    }

    private static func temporaryRoot() -> URL {
        FileManager.default.temporaryDirectory.appending(path: "feynt-prompts-\(UUID().uuidString)")
    }

    private static func files(_ root: URL) -> [URL] {
        let all = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil)
        return (all?.allObjects as? [URL] ?? []).filter { $0.pathExtension == "safetensors" }
    }

    private static func sizes(_ root: URL) -> [String: Int] {
        Dictionary(uniqueKeysWithValues: files(root).map { file in
            let size = try? FileManager.default.attributesOfItem(atPath: file.path)[.size] as? Int
            return (file.lastPathComponent, size ?? 0)
        })
    }

    @Test func cyrillicLettersOfAByteLevelVocabularyAreFound() {
        // A byte-level entry spells "о" as 0xD0 0xBE, "А" as 0xD0 0x90, "Э" as 0xD0 0xAD and
        // U+052F as 0xD4 0xAF; 0xD4 0xB0 is past the Cyrillic blocks.
        for token in ["\u{D0}\u{BE}", "\u{120}\u{D0}\u{132}", "\u{D0}\u{143}", "\u{D4}\u{AF}", "слово"] {
            #expect(DFlashEngine.spellsCyrillic(token), "\(token.unicodeScalars.map(\.value))")
        }
        for token in ["\u{D0}", "\u{D4}\u{B0}", "\u{C3}\u{A9}", "\u{120}the", "\u{BE}\u{D0}", ""] {
            #expect(!DFlashEngine.spellsCyrillic(token), "\(token.unicodeScalars.map(\.value))")
        }
    }

    /// With the model's MTP head the reply is the same and its drafts make rounds; the head's
    /// state is kept in every snapshot, so the next turn drafts from the first token; and a
    /// reply mlx decodes leaves the conversation without the head, not with a wrong one.
    @Test func qwen4HeadDraftsFollowTheCache() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let (config, model) = try Self.qwen4()
        let head = try Self.qwen4Head(config)
        func greedy(_ prompt: [Int], _ count: Int) throws -> [Int] {
            let cache = try model.newCache(parameters: nil)
            return Array(
                try TokenIterator(
                    input: LMInput(tokens: MLXArray(prompt.map { Int32($0) })), model: model,
                    cache: cache, processor: nil, sampler: ArgMaxSampler(), maxTokens: count))
        }
        let generator = CachedPlainGenerator(
            model: model, prefixCache: PrefixCache(), drafter: head)
        #expect(generator.hasHead)
        // Three tokens a turn, two drafts at most: the rounds on a random head's drafts come
        // to rest at the fifth miss, and a conversation's turns share what the rounds learnt.
        let limit = GenerateParameters(maxTokens: 3, temperature: 0)
        func turn(_ prompt: [Int], root: Int?, checkpoints: [Int], _ parameters: GenerateParameters)
            throws -> ([Int], CachedPlainGenerator.Statistics)
        {
            var reply = [Int]()
            let statistics = try generator.generate(
                prompt: prompt, root: root, checkpoints: checkpoints, parameters: parameters,
                stopTokens: [], isCancelled: { false }, onToken: { reply.append($0) })
            return (reply, statistics)
        }

        // A cold prompt, read in three parts: to the root, to the checkpoint, to its end.
        let first = [3, 4, 5, 6, 9, 10, 17, 21, 30]
        let (reply, cold) = try turn(first, root: 3, checkpoints: [6], limit)
        #expect(reply == (try greedy(first, 3)))
        #expect((cold.metal?.drafts ?? 0) > 0)

        // The next turn starts from the end of the reply, with the head's state beside it.
        let second = first + reply + [40, 41]
        let (reply2, warm) = try turn(second, root: 3, checkpoints: [], limit)
        #expect(warm.reusedPromptTokens == first.count + reply.count)
        #expect(reply2 == (try greedy(second, 3)))
        #expect((warm.metal?.drafts ?? 0) > 0)

        // A new conversation of the same agent starts from the root's snapshot, and drafts.
        let other = Array(first.prefix(3)) + [50, 51, 52, 53]
        let (reply3, rooted) = try turn(other, root: 3, checkpoints: [], limit)
        #expect(rooted.reusedPromptTokens == 3)
        #expect(reply3 == (try greedy(other, 3)))
        #expect((rooted.metal?.drafts ?? 0) > 0)

        // A reply with a processor is mlx's: its snapshot has no state of the head, and the
        // turn after it decodes on Metal without drafts.
        var penalized = limit
        penalized.repetitionPenalty = 1.1
        let third = second + reply2 + [60, 61]
        let (reply4, sampled) = try turn(third, root: 3, checkpoints: [], penalized)
        #expect(sampled.metal == nil)
        let fourth = third + reply4 + [70, 71]
        let (reply5, after) = try turn(fourth, root: 3, checkpoints: [], limit)
        #expect(after.reusedPromptTokens == third.count + reply4.count)
        #expect(reply5 == (try greedy(fourth, 3)))
        #expect(after.metal != nil)
        #expect(after.metal?.drafts == 0)
    }

    /// What the rounds learnt of a conversation the head does not draft goes with each of
    /// its snapshots: the next turn rests from the first token whether it starts from the
    /// end of the reply or, its prompt rewritten, from a snapshot taken on the way there.
    @Test func qwen4HeadRestFollowsTheSnapshots() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let (config, model) = try Self.qwen4()
        let generator = CachedPlainGenerator(
            model: model, prefixCache: PrefixCache(), drafter: try Self.qwen4Head(config))
        func turn(_ prompt: [Int], checkpoints: [Int], _ count: Int) throws
            -> ([Int], CachedPlainGenerator.Statistics)
        {
            var reply = [Int]()
            let statistics = try generator.generate(
                prompt: prompt, root: 3, checkpoints: checkpoints,
                parameters: GenerateParameters(maxTokens: count, temperature: 0),
                stopTokens: [], isCancelled: { false }, onToken: { reply.append($0) })
            return (reply, statistics)
        }

        // A reply long enough for the rounds on a random head's drafts to come to rest.
        let first = [3, 4, 5, 6, 9, 10, 17, 21, 30]
        let (reply, cold) = try turn(first, checkpoints: [], 24)
        let drafts = try #require(cold.metal?.drafts)
        #expect(drafts > 0 && drafts < 24)

        // From the end of the reply, with a snapshot on the way to the prompt's end.
        let held = first.count + reply.count
        let second = first + reply + [40, 41, 42, 43]
        let (_, warm) = try turn(second, checkpoints: [held + 2], 3)
        #expect(warm.reusedPromptTokens == held)
        #expect(warm.metal?.drafts == 0)

        // The prompt rewritten after that snapshot: the turn starts from it, and rests.
        let third = Array(second.prefix(held + 2)) + [50, 51]
        let (_, rewritten) = try turn(third, checkpoints: [], 3)
        #expect(rewritten.reusedPromptTokens == held + 2)
        #expect(rewritten.metal?.drafts == 0)

        // Another conversation of the same agent starts from the root, and afresh.
        let other = Array(first.prefix(3)) + [60, 61, 62, 63]
        let (_, rooted) = try turn(other, checkpoints: [], 3)
        #expect(rooted.reusedPromptTokens == 3)
        #expect((rooted.metal?.drafts ?? 0) > 0)
    }

    /// A root holds no conversation's rounds, even one of the tokens a conversation's own
    /// snapshot, since dropped, held with them.
    @Test func qwen4HeadRestStaysOutOfARoot() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let (config, model) = try Self.qwen4()
        // One snapshot of its own: each one stored drops the one before.
        let generator = CachedPlainGenerator(
            model: model, prefixCache: PrefixCache(slots: 1, byteLimit: 1 << 30),
            drafter: try Self.qwen4Head(config))
        func turn(_ prompt: [Int], root: Int, checkpoints: [Int], _ count: Int) throws
            -> ([Int], CachedPlainGenerator.Statistics)
        {
            var reply = [Int]()
            let statistics = try generator.generate(
                prompt: prompt, root: root, checkpoints: checkpoints,
                parameters: GenerateParameters(maxTokens: count, temperature: 0),
                stopTokens: [], isCancelled: { false }, onToken: { reply.append($0) })
            return (reply, statistics)
        }

        // A conversation whose rounds rest, with a snapshot of its own at `shared` tokens.
        let first = [3, 4, 5, 6, 9, 10, 17, 21, 30]
        let (reply, _) = try turn(first, root: 3, checkpoints: [], 24)
        let shared = first.count + reply.count + 2
        let second = first + reply + [40, 41, 42, 43]
        let (_, resting) = try turn(second, root: 3, checkpoints: [shared], 3)
        #expect(resting.reusedPromptTokens == shared - 2)
        #expect(resting.metal?.drafts == 0)

        // The same tokens as an agent's root, read again from the first root.
        let third = Array(second.prefix(shared)) + [70, 71, 72]
        let (_, made) = try turn(third, root: shared, checkpoints: [], 3)
        #expect(made.reusedPromptTokens == 3)

        // A conversation that starts from that root starts afresh.
        let fourth = Array(second.prefix(shared)) + [80, 81]
        let (_, rooted) = try turn(fourth, root: shared, checkpoints: [], 3)
        #expect(rooted.reusedPromptTokens == shared)
        #expect((rooted.metal?.drafts ?? 0) > 0)
    }
}
