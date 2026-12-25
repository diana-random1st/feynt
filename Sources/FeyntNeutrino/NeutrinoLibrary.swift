import Darwin
import Foundation
import Metal

public enum NeutrinoError: LocalizedError {
    case library(String)
    case load(String)
    /// A Metal command buffer never finished. The context is unusable until `recover`.
    case stalled(String)
    case failed(String)

    public var errorDescription: String? {
        switch self {
        case .library(let detail): return "The Neutrino-2 runtime did not load: \(detail)"
        case .load(let detail): return "Neutrino-2 did not load: \(detail)"
        case .stalled(let detail): return "The GPU stalled: \(detail)"
        case .failed(let detail): return "Neutrino-2 failed: \(detail)"
        }
    }
}

/// Fermion's compiled Metal runtime, opened at run time.
///
/// Its interface is the one `fermion/_neutrino2/engine.py` declares. Opened with `dlopen`
/// rather than linked, so the app starts on a Mac where the library cannot load. One thread
/// at a time may use a context.
final class NeutrinoLibrary {
    typealias Context = UnsafeMutableRawPointer
    typealias Ints = UnsafeMutablePointer<UInt32>
    typealias Signed = UnsafeMutablePointer<Int32>
    typealias Floats = UnsafeMutablePointer<Float>
    typealias Text = UnsafePointer<CChar>

    private typealias Create = @convention(c) (Text, Text, UInt32, Text, Int32) -> Context?
    private typealias Act = @convention(c) (Context) -> Void
    private typealias Flag = @convention(c) (Context) -> Int32
    private typealias Measure = @convention(c) (Context) -> Double
    private typealias Position = @convention(c) (Context) -> UInt32
    private typealias Message = @convention(c) (Context) -> Text?
    private typealias LoadDraft = @convention(c) (Context, Text) -> Int32
    private typealias Prefill = @convention(c) (Context, UnsafePointer<UInt32>, UInt32, Floats?) -> Int32
    private typealias Step = @convention(c) (Context, UInt32, Floats?) -> Int32
    private typealias Verify = @convention(c) (Context, UnsafePointer<UInt32>, UnsafePointer<Int32>?, UInt32, Ints, Floats?) -> Int32
    private typealias Commit = @convention(c) (Context, UnsafePointer<UInt32>, UInt32) -> Int32
    private typealias Margins = @convention(c) (Context, Floats, UInt32) -> Void
    private typealias TokenFlag = @convention(c) (Context, UInt32) -> Int32
    private typealias Save = @convention(c) (Context, UInt32, Int32) -> Int32
    private typealias Clear = @convention(c) (Context, Int32) -> Void
    private typealias SlotSize = @convention(c) (Context, UInt32) -> UInt64
    private typealias SlotPosition = @convention(c) (Context, UInt32) -> UInt32
    private typealias Memory = @convention(c) (Context, UnsafeMutablePointer<UInt64>, UnsafeMutablePointer<UInt64>) -> Void
    private typealias Recover = @convention(c) (Context, Double) -> Int32
    private typealias SaveFile = @convention(c) (Context, UInt32, Text, UnsafePointer<UInt8>?, UnsafePointer<UInt32>?, UInt32) -> Int32
    private typealias LoadFile = @convention(c) (Context, UInt32, Text, UnsafePointer<UInt8>?, Ints, UInt32, Ints) -> Int32
    private typealias Begin = @convention(c) (
        Context, UInt32, Float, Float, Int32, UInt32, Float, Ints, Floats, Floats, Ints, Ints?, Floats?
    ) -> Int32
    private typealias Expand = @convention(c) (
        Context, UInt32, UInt32, UnsafePointer<UInt32>, UnsafePointer<UInt32>, UnsafePointer<UInt32>,
        Float, Float, Int32, UInt32, UnsafePointer<Float>?, Ints, Ints, Floats, Floats, Ints, Ints?, Floats?
    ) -> Int32
    private typealias Tree = @convention(c) (
        Context, UInt32, UInt32, UInt32, Int32, Float, Float, Int32,
        UnsafePointer<Float>, UnsafePointer<Float>, UnsafePointer<Float>, Float, Float, Float, Float,
        UnsafePointer<Float>?, UnsafePointer<Float>?, Ints, Ints, Floats, Floats,
        Ints, Signed, Ints, Signed, Floats, Signed, Ints?, Floats?
    ) -> Int32

    private let context: Context
    private let destroy: Act
    private let resetCache: Act
    private let getPosition: Position
    private let prefillTokens: Prefill
    private let stepToken: Step
    private let verifyTree: Verify
    private let commitPath: Commit
    private let verifyMargins: Margins
    private let margin: Measure
    private let gpuTime: Measure
    private let draftTime: Measure
    private let verifyTime: Measure
    private let verifyExperts: Measure
    private let tier1: TokenFlag
    private let snapshotSave: Save
    private let snapshotRestore: TokenFlag
    private let snapshotClear: Clear
    private let snapshotPosition: SlotPosition
    private let snapshotSize: SlotSize
    private let snapshotSaveFile: SaveFile
    private let snapshotLoadFile: LoadFile
    private let poisoned: Flag
    private let lastError: Message
    private let gpuMemory: Memory
    private let tryRecover: Recover
    private let begin: Begin
    private let expand: Expand
    private let tree: Tree

    let contextLength: Int
    let hasDraft: Bool
    /// Most tokens the draft head proposes in one pass: 15 where the GPU has the matrix
    /// instructions its larger kernel needs, 7 elsewhere.
    let draftWidth: Int

    static let shortlist = 128
    static let batch = 16

    /// One row of logits per verified token, reused by every call.
    let logits = Floats.allocate(capacity: batch * NeutrinoToken.vocabulary)
    private let argmax = Ints.allocate(capacity: batch)
    private let margins = Floats.allocate(capacity: batch)
    private let shortlistIDs = Ints.allocate(capacity: 32 * shortlist)
    private let shortlistProbs = Floats.allocate(capacity: 32 * shortlist)

    init(library: URL, metallib: URL, model: URL, draft: URL?, contextLength: Int, cache: String) throws {
        // Reads a prompt of up to 384 new tokens in one pass; every pass costs the same
        // experts whether it carries 128 tokens or 384. The library reads it once, here.
        setenv("FV51_PREFILL_CHUNK", "512", 0)
        if MTLCreateSystemDefaultDevice()?.supportsFamily(.apple10) != true {
            // The defaults are tuned for the M5. On an M3 Max these take 7% off a single step
            // and 9% off verifying a draft, with the same tokens.
            setenv("FV51_M1_CB_MODE", "2", 0)
            setenv("FV51_MOE_CB_MODE", "2", 0)
            setenv("FV51_MPP_TR", "0", 0)
        }
        guard let handle = dlopen(library.path, RTLD_NOW | RTLD_LOCAL) else {
            throw NeutrinoError.library(dlerror().map { String(cString: $0) } ?? library.path)
        }
        func symbol<T>(_ name: String, _ type: T.Type) throws -> T {
            guard let address = dlsym(handle, "fv51_" + name) else { throw NeutrinoError.library("no fv51_\(name)") }
            return unsafeBitCast(address, to: type)
        }
        destroy = try symbol("destroy", Act.self)
        resetCache = try symbol("reset_cache", Act.self)
        getPosition = try symbol("get_pos", Position.self)
        prefillTokens = try symbol("prefill_tokens", Prefill.self)
        stepToken = try symbol("step_token", Step.self)
        verifyTree = try symbol("verify_tree", Verify.self)
        commitPath = try symbol("commit_tree_path", Commit.self)
        verifyMargins = try symbol("last_verify_margins", Margins.self)
        margin = try symbol("last_margin", Measure.self)
        gpuTime = try symbol("last_gpu_ms", Measure.self)
        draftTime = try symbol("last_draft_ms", Measure.self)
        verifyTime = try symbol("last_verify_ms", Measure.self)
        verifyExperts = try symbol("last_verify_avg_unique_experts", Measure.self)
        tier1 = try symbol("is_tier1_token", TokenFlag.self)
        snapshotSave = try symbol("snapshot_save", Save.self)
        snapshotRestore = try symbol("snapshot_restore", TokenFlag.self)
        snapshotClear = try symbol("snapshot_clear", Clear.self)
        snapshotPosition = try symbol("snapshot_pos", SlotPosition.self)
        snapshotSize = try symbol("snapshot_bytes", SlotSize.self)
        snapshotSaveFile = try symbol("snapshot_save_file_ex", SaveFile.self)
        snapshotLoadFile = try symbol("snapshot_load_file_ex", LoadFile.self)
        poisoned = try symbol("is_poisoned", Flag.self)
        lastError = try symbol("last_error", Message.self)
        gpuMemory = try symbol("gpu_mem", Memory.self)
        tryRecover = try symbol("try_recover", Recover.self)
        begin = try symbol("eagle3_begin", Begin.self)
        expand = try symbol("eagle3_expand", Expand.self)
        let create = try symbol("create_ex", Create.self)
        let loadDraft = try symbol("load_spec", LoadDraft.self)
        let draftKind = try symbol("spec_kind", Flag.self)
        let hasMatrixUnits = try symbol("has_mpp", Flag.self)

        guard let created = create(model.path, metallib.path, UInt32(contextLength), cache, 0) else {
            throw NeutrinoError.load("the runtime refused \(model.lastPathComponent)")
        }
        context = created
        self.contextLength = contextLength
        var drafting = false
        if let draft { drafting = loadDraft(created, draft.path) == 0 && draftKind(created) == 2 }
        hasDraft = drafting
        let wide = hasMatrixUnits(created) != 0
        draftWidth = wide ? 15 : 7
        tree = try symbol(wide ? "eagle3_draft_tree16" : "eagle3_draft_tree", Tree.self)
    }

    deinit {
        destroy(context)
        logits.deallocate()
        argmax.deallocate()
        margins.deallocate()
        shortlistIDs.deallocate()
        shortlistProbs.deallocate()
    }

    private func check(_ ok: Bool, _ what: String) throws {
        guard !ok else { return }
        let detail = lastError(context).map { String(cString: $0) } ?? ""
        let text = detail.isEmpty ? "\(what) at \(position)" : "\(what) at \(position): \(detail)"
        throw poisoned(context) != 0 ? NeutrinoError.stalled(text) : NeutrinoError.failed(text)
    }

    // MARK: - Reading and stepping

    var position: Int { Int(getPosition(context)) }
    var lastMargin: Double { margin(context) }
    var lastStepMS: Double { gpuTime(context) }
    var lastVerifyMS: Double { verifyTime(context) }
    var lastVerifyExperts: Double { verifyExperts(context) }

    func reset() { resetCache(context) }

    /// Whether the token is one the draft head's short vocabulary covers.
    func isCommon(_ token: Int32) -> Bool { tier1(context, UInt32(token)) != 0 }

    /// Returns the likeliest next token; the first row of `logits` is filled on request.
    func prefill(_ tokens: ArraySlice<Int32>, logits wanted: Bool) throws -> Int32 {
        let input = tokens.map(UInt32.init)
        let next = prefillTokens(context, input, UInt32(input.count), wanted ? logits : nil)
        try check(next >= 0, "reading \(input.count) tokens")
        return next
    }

    func step(_ token: Int32, logits wanted: Bool) throws -> Int32 {
        let next = stepToken(context, UInt32(token), wanted ? logits : nil)
        try check(next >= 0, "a decode step")
        return next
    }

    /// Runs a tree of tokens in one pass and returns the likeliest successor of each.
    /// Nothing enters the cache until `commit`.
    func verify(_ tokens: [Int32], parents: [Int32]?, logits wanted: Bool) throws -> [Int32] {
        let input = tokens.map(UInt32.init)
        let status = verifyTree(context, input, parents, UInt32(input.count), argmax, wanted ? logits : nil)
        try check(status == 0, "verifying \(input.count) tokens")
        return (0 ..< input.count).map { Int32(argmax[$0]) }
    }

    func commit(_ path: [Int]) throws {
        try check(commitPath(context, path.map(UInt32.init), UInt32(path.count)) == 0, "committing a draft")
    }

    /// How far each verified position's best token led the second best.
    func lastMargins(_ count: Int) -> [Double] {
        verifyMargins(context, margins, UInt32(count))
        return (0 ..< count).map { Double(margins[$0]) }
    }

    // MARK: - Snapshots

    func save(slot: Int, full: Bool) -> Bool { snapshotSave(context, UInt32(slot), full ? 1 : 0) == 0 }
    func restore(slot: Int) -> Bool { snapshotRestore(context, UInt32(slot)) == 0 }
    func clear(slot: Int) { snapshotClear(context, Int32(slot)) }
    func position(slot: Int) -> Int { Int(snapshotPosition(context, UInt32(slot))) }
    func bytes(slot: Int) -> Int { Int(snapshotSize(context, UInt32(slot))) }

    /// Writes a snapshot with its tokens; `key` has to be given again to read it.
    func write(slot: Int, to file: URL, key: [UInt8], tokens: [Int32]) -> Bool {
        let input = tokens.map(UInt32.init)
        return snapshotSaveFile(context, UInt32(slot), file.path, key, input, UInt32(input.count)) == 0
    }

    /// The tokens of a snapshot read into `slot`, or nil when the file does not match.
    func read(slot: Int, from file: URL, key: [UInt8]) -> [Int32]? {
        var tokens = [UInt32](repeating: 0, count: contextLength)
        var count: UInt32 = 0
        guard snapshotLoadFile(context, UInt32(slot), file.path, key, &tokens, UInt32(contextLength), &count) == 0,
            count <= contextLength
        else { return nil }
        return tokens.prefix(Int(count)).map { Int32(bitPattern: $0) }
    }

    var memory: (used: Int, budget: Int) {
        var used: UInt64 = 0
        var budget: UInt64 = 0
        gpuMemory(context, &used, &budget)
        return (Int(used), Int(budget))
    }

    /// Frees the snapshots and waits for a stalled GPU queue to drain.
    func recover(timeout: Double) -> Bool { poisoned(context) == 0 || tryRecover(context, timeout) == 0 }

    // MARK: - Drafting

    private func shortlist(_ slot: Int) -> Distribution {
        var out = Distribution()
        for index in slot * Self.shortlist ..< (slot + 1) * Self.shortlist where shortlistProbs[index] > 0 {
            out.append(Int32(shortlistIDs[index]), Double(shortlistProbs[index]))
        }
        return out
    }

    /// The whole draft in one command buffer. Nil when the head expects no gain from drafting.
    func draftTree(
        anchor: Int32, depth: Int, width: Int, branch: Bool, sampling: Sampling, cost: DraftCost
    ) throws -> (draft: Draft?, attempt: DraftAttempt) {
        let slots = draftWidth + 1
        let sampled = sampling.temperature > 0
        let random = sampled ? (0 ..< 64).map { _ in Float.random(in: 0 ..< 1) } : nil
        let branchRandom = sampled ? (0 ..< 32).map { _ in Float.random(in: 0 ..< 1) } : nil
        var count: UInt32 = 0
        var steps: UInt32 = 1
        var firstConfidence: Float = 0
        var expected: Float = 0
        var tokens = [UInt32](repeating: 0, count: slots)
        var parents = [Int32](repeating: 0, count: slots)
        var depths = [UInt32](repeating: 0, count: slots)
        var topChild = [Int32](repeating: -1, count: slots)
        var confidence = [Float](repeating: -1, count: slots)
        var lists = [Int32](repeating: -1, count: slots)
        let status = tree(
            context, UInt32(anchor), UInt32(min(max(1, depth), slots - 1)), UInt32(min(max(1, width), slots - 1)),
            branch ? 1 : 0, sampling.temperature, sampling.topP, sampled ? 1 : 0,
            cost.verifyMS, cost.scale, cost.offset, cost.stepMS, cost.pairStepMS, cost.minGain, cost.minGainSingle,
            random, branchRandom, &count, &steps, &firstConfidence, &expected,
            &tokens, &parents, &depths, &topChild, &confidence, &lists,
            sampled ? shortlistIDs : nil, sampled ? shortlistProbs : nil)
        try check(status == 0, "drafting")
        let attempt = DraftAttempt(
            stepMS: draftTime(context) / Double(max(1, steps)), firstConfidence: Double(firstConfidence))
        guard count > 1 else { return (nil, attempt) }
        let nodes = 0 ..< min(Int(count), slots)
        var draft = Draft(source: .head, tokens: nodes.map { Int32(tokens[$0]) })
        draft.parents = nodes.map { parents[$0] }
        draft.depths = nodes.map { Int(depths[$0]) }
        draft.topChild = nodes.map { Int(topChild[$0]) }
        draft.confidence = nodes.map { confidence[$0] >= 0 ? Double(confidence[$0]) : nil }
        draft.proposals = nodes.map { sampled && lists[$0] >= 0 ? shortlist(Int(lists[$0])) : nil }
        draft.expectedSpeed = Double(expected)
        return (draft, attempt)
    }

    struct HeadStep {
        var token: Int32
        var confidence: Double
        var proposal: Distribution?
        var state: UInt32
        var ms: Double
    }

    /// The first draft token over the full vocabulary, which `draftTree` does not cover.
    func draftBegin(anchor: Int32, sampling: Sampling) throws -> HeadStep {
        let sampled = sampling.temperature > 0
        return try draftStep(sampled) { top, probs, confidence, token, lists, listProbs in
            begin(
                context, UInt32(anchor), sampling.temperature, sampling.topP, 1, 1,
                sampled ? .random(in: 0 ..< 1) : 0.5, top, probs, confidence, token, lists, listProbs)
        }
    }

    /// The next one, `depth` tokens into the draft.
    func draftNext(
        depth: Int, token: Int32, parent: UInt32, ancestors: UInt32, sampling: Sampling
    ) throws -> HeadStep {
        let sampled = sampling.temperature > 0
        let random = [Float.random(in: 0 ..< 1)]
        var state = [UInt32](repeating: 0, count: 4)
        var step = try draftStep(sampled) { top, probs, confidence, out, lists, listProbs in
            expand(
                context, 1, UInt32(depth), [UInt32(token)], [parent], [ancestors], sampling.temperature,
                sampling.topP, 1, 1, sampled ? random : nil, &state, top, probs, confidence, out, lists, listProbs)
        }
        step.state = state[0]
        return step
    }

    private func draftStep(
        _ sampled: Bool, _ call: (Ints, Floats, Floats, Ints, Ints?, Floats?) -> Int32
    ) throws -> HeadStep {
        var top = [UInt32](repeating: 0, count: 32)
        var probs = [Float](repeating: 0, count: 32)
        var confidence = [Float](repeating: 0, count: 4)
        var token = [UInt32](repeating: 0, count: 4)
        let status = call(
            &top, &probs, &confidence, &token, sampled ? shortlistIDs : nil, sampled ? shortlistProbs : nil)
        try check(status == 0, "drafting")
        return HeadStep(
            token: Int32(token[0]), confidence: Double(confidence[0]), proposal: sampled ? shortlist(0) : nil,
            state: 0, ms: draftTime(context))
    }
}
