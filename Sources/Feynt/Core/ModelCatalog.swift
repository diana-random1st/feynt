import Foundation

/// A model the app offers, with the drafter that makes it fast when one pays for itself.
///
/// Two tiers, which is what an agent needs: one strong model for the work itself, and
/// small fast ones for what it hands off - summarise, extract, classify. Every entry was
/// measured against its own plain decode, warm, and keeps a drafter only if speculation
/// speeds it up (the reasons are on each entry).
///
/// Qwen4-35B-A3B is the default. On Qwen's own agent benchmarks it leads the 27B by a wide
/// margin - DeepSWE 61.8 against 42.2, Terminal Bench 21.2 against 5.6, APEX Agents 59.0
/// against 47.5 - and here it decodes ~113 tok/s against the 27B's 35-40 with a drafter.
///
/// Qwen3.6-35B-A3B Uncensored and Qwen3.8-27B (uncensored, stock with DFlash 2, with
/// NVIDIA's 4B draft, with harness-hub's pi adapter) left the catalog on 2026-12-07 for
/// Qwen4 and came back on 2026-12-17. Dropping them left nothing between 34 GB of Qwen4
/// and the 4B: a machine without the memory for Qwen4 lost its strong model, and the
/// low-memory mode, written for the 3.6's shape, lost the only model it runs. Their
/// numbers were measured before the Metal decoder and are dated on each entry.

/// How a model's drafter proposes tokens.
enum DrafterKind: Hashable {
    /// A DFlash block drafter: one forward proposes a whole block.
    case dflash
    /// A complete model drafting one token per forward (``ExternalDraftGenerator``).
    case external
    /// The model's own MTP head, drafting the next token inside the Metal decoder's rounds
    /// (``CachedPlainGenerator``).
    case mtpHead
}

/// Which runtime reads a model's weights.
enum EngineKind: Hashable {
    case mlx
    /// Fermion's packed format, run by ``NeutrinoEngine``.
    case neutrino
}

/// A model's own terms, shown beside it; whether they allow a use is for the user to check.
struct ModelLicense: Hashable {
    let name: String
    let summary: String
    let url: URL
    /// The line the licence wants shown wherever the model is offered.
    let attribution: String
}

struct ModelSpec: Identifiable, Hashable {
    let id: String
    let title: String
    let subtitle: String
    let repo: String
    let approximateBytes: Int64
    /// Repo of the DFlash drafter trained against this target, when speculation pays for
    /// itself here. `nil` is a measured decision, not a gap: a model whose step is too
    /// cheap to amortise a drafter runs faster without one, and every entry in the catalog
    /// today has earned its drafter on the numbers.
    let drafterRepo: String?
    let drafterApproximateBytes: Int64
    /// The files of `drafterRepo` that are the drafter, when it is a part of a larger
    /// repository; `nil` for the whole root.
    var drafterFiles: [String]? = nil
    /// Most tokens a request may hold, prompt and reply together; `nil` for no cap beyond
    /// the model's own. Set where a model is chosen for its memory footprint, since the KV
    /// cache and the prefill grow with the context and would otherwise spend the saving.
    var contextLimit: Int? = nil
    /// One line for an agent choosing a model through `list_models`.
    var bestFor: String = ""
    /// What the drafter is: a DFlash block drafter, or a complete model that drafts one
    /// token per forward (``ExternalDraftGenerator``).
    var drafterKind: DrafterKind = .dflash
    /// A PEFT LoRA applied on top of the weights at load (``LoRAAdapter``); `nil` for none.
    var adapterRepo: String? = nil
    var adapterApproximateBytes: Int64 = 0
    /// Runs in the low-memory mode (experts streamed from the SSD by ``StreamingMoEEngine``)
    /// when that is switched on. Only the Qwen3.6 35B-A3B: the runtime is written for its shape.
    var lowMemory: Bool = false
    /// The only files of the repository's root to download; `nil` for all of them.
    var files: [String]? = nil
    /// The folder on disk when it is not named after the repository.
    var directory: String? = nil
    var engine: EngineKind = .mlx
    var license: ModelLicense? = nil
    /// The commit to download; `nil` for the newest.
    var revision: String? = nil
    var drafterRevision: String? = nil
    /// SHA-256 of files that must arrive exactly as they were tested, the drafter's included.
    var checksums: [String: String] = [:]

    var directoryName: String {
        directory ?? repo.split(separator: "/").last.map(String.init) ?? repo
    }

    /// The drafter as its own downloadable spec, or `nil` for a model that runs plain.
    var drafter: ModelSpec? {
        guard let drafterRepo else { return nil }
        var spec = ModelSpec(
            id: "\(id).drafter",
            title: "Drafter for \(title)",
            subtitle: "speculative drafter",
            repo: drafterRepo,
            approximateBytes: drafterApproximateBytes,
            drafterRepo: drafterRepo,
            drafterApproximateBytes: drafterApproximateBytes)
        if let drafterFiles {
            spec.files = drafterFiles
            // A part of a repository is not the model the repository's name promises.
            spec.directory = "\(spec.directoryName)-drafter"
        }
        spec.revision = drafterRevision
        spec.checksums = checksums
        return spec
    }

    /// The adapter as its own downloadable spec, or `nil` for a model without one.
    var adapter: ModelSpec? {
        guard let adapterRepo else { return nil }
        return ModelSpec(
            id: "\(id).adapter",
            title: "Adapter for \(title)",
            subtitle: "LoRA adapter",
            repo: adapterRepo,
            approximateBytes: adapterApproximateBytes,
            drafterRepo: nil,
            drafterApproximateBytes: 0)
    }

    /// Everything this model needs on disk: itself, its drafter and its adapter.
    var artifacts: [ModelSpec] { [self] + [drafter, adapter].compactMap { $0 } }

    /// Bytes a fresh download costs.
    var totalApproximateBytes: Int64 {
        approximateBytes + (drafterRepo == nil ? 0 : drafterApproximateBytes)
            + (adapterRepo == nil ? 0 : adapterApproximateBytes)
    }
}

enum ModelCatalog {
    /// The one that fits in 8 GB: the whole process, weights and context, stays under it.
    /// For summaries and log digging on a machine that has to keep its memory for
    /// something else, not for speed - a 35B-A3B MoE decodes faster than any dense model
    /// this size (Qwen3.6's ran 56-58 tok/s on a 36k-token log against 31-47 for
    /// Qwen3.5-9B).
    ///
    /// Footprint measured with `/usr/bin/time -l`, MLX's buffer cache capped as the app
    /// caps it: 6.3 GB at 36k tokens of context, 7.1 at 51k, 8.0 at 63k, 8.9 at 75k -
    /// about 75 MB per thousand tokens on top of the weights. The limit leaves room under
    /// 8 GB. Decode runs 108-121 tok/s on short work and 62 at 51k; reading the prompt,
    /// 930-1330 tok/s.
    ///
    /// No drafter. The 9B's z-lab drafter accepted 1.6-1.8 tokens a round on summaries and
    /// slowed them down, and on this model it would cost more of the budget than the 3 GB
    /// of weights could spare.
    static let small = ModelSpec(
        id: "small",
        title: "Qwen3.5-4B",
        subtitle: "small, fits in 8 GB",
        repo: "mlx-community/Qwen3.5-4B-MLX-4bit",
        approximateBytes: 3_030_000_000,
        drafterRepo: nil,
        drafterApproximateBytes: 0,
        contextLimit: 56_000,
        bestFor: "summaries and logs within an 8 GB budget, up to 56k tokens")

    /// The fast one, for the small jobs an agent hands off: summarise, extract, classify,
    /// look something up with the read-only tools. 1.7 GB, and it decodes faster than any
    /// other model here - 241 tok/s on a short prompt, 123 on a 36k-token log, 77 at 100k,
    /// where the 35B-A3B MoE manages 48-53 on an 8k-token summary.
    ///
    /// Picked on an agent-shaped check, 2026-10-07, against Qwen3.5-4B, the 4B with z-lab's
    /// DFlash drafter, LFM2.5-8B-A1B and the MoE: a value looked up with read_file, a file
    /// found with grep, JSON extracted from a message, five lines classified. It got all
    /// four right, as did both 4Bs and the MoE; LFM2.5 returned nothing for the last two.
    /// The drafter slowed the 4B (65-68 against 92 tok/s at 1.74 accepted a round), so this
    /// one runs plain.
    ///
    /// Footprint 3.1 GB short, 5.3 at 36k, 6.7 at 100k - about 22 MB per thousand tokens -
    /// so the cap keeps it under 8 GB with the same margin as the 4B.
    static let tiny = ModelSpec(
        id: "tiny",
        title: "Qwen3.5-2B",
        subtitle: "fastest, for simple agent work",
        repo: "mlx-community/Qwen3.5-2B-MLX-4bit",
        approximateBytes: 1_720_000_000,
        drafterRepo: nil,
        drafterApproximateBytes: 0,
        contextLimit: 120_000,
        bestFor: "the fastest: summarise, extract JSON, classify, short lookups; give it the files rather than asking it to search")

    /// Qwen4-35B-A3B Uncensored, the default: a MoE that reads ~3B of its 35B parameters
    /// per token, with sparse attention (QSA), hyper-connections and an n-gram embedding.
    ///
    /// OpenUncensored's weights: the refusal directions ablated from the residual writers
    /// of layers 8-33, everything else byte-identical to Qwen's. Their card, on 100
    /// held-out harmful prompts: refusals 97 -> 2 with thinking off, 99 -> 1 with it on;
    /// MMLU 70.0% -> 71.3%. InterpreticAI's Uncensored-v2 was the other candidate and
    /// removes only political censorship - it still refuses 96 of 100 of those prompts.
    /// Chungulus's 4-bit conversion keeps the router gates at 8 bits and comes out 1.7 GB
    /// larger than mlx-community's plain 4-bit of the stock weights. Those gates kept every
    /// MoE layer off the fused decode path (65 tok/s) until the fork aligned them at load;
    /// now it decodes like the stock 4-bit, 97-103 tok/s on short work against 99-103 on the
    /// same loaded machine, and 63-83 at pi's 53k-token context. Prompts read at ~930 tok/s.
    ///
    /// Plain 4-bit, not an oQ4e build with its MTP head: oQ4e keeps every dense projection
    /// at 8 bits, which a 3B-active MoE reads in full per token. Measured on an M3 Max on
    /// the stock weights, the same prompt: 4-bit 113 tok/s, oQ4e 69, oQ4e with MTP 80.
    ///
    /// The drafter is the stock model's own MTP head, taken alone from Unsloth's 4-bit
    /// conversion of the stock weights (544 MB; it is the only conversion that ships the
    /// head beside plain 4-bit weights). The Metal decoder runs it after each step and
    /// verifies its draft in the same round as the known token, so the reply is the plain
    /// decode's token for token. On these ablated weights through the app, counter-ordered
    /// on an M3 Max: English and Russian prose and new code +13-17% over single steps at
    /// 300 tokens, with 71-83% of the drafts kept; recorded agent turns +6.5% over the
    /// context's rounds alone. Where its drafts miss the rounds rest: a Russian plan that
    /// keeps half of them runs 2-3% slower, a Chinese reply that keeps few 4-7% slower over
    /// its first 200 tokens and 2% over 1,200. `FEYNT_METAL_HEAD=0` switches it off.
    ///
    /// Not a DFlash drafter. RadixArk's DFlash 2 drafter for Qwen4 runs here (the fork's Qwen4
    /// answers the tap and capture keys), and loses: 400 tokens on an M3 Max, plain against
    /// speculative, prose 115 / 86 tok/s at 1.0 accepted per round, agent 103 / 84 at
    /// 1.47, a 25k-token prompt 99 / 84 at 1.58; only long code gains, 131 at 2.86 against
    /// 115. Below ~1.75 accepted the gate decodes plainly, and each of those steps still
    /// pays the tap and the drafter's context update. It was trained against the stock
    /// weights, and an ablated model would accept less still.
    static let qwen4Uncensored = ModelSpec(
        id: "qwen4-uncensored",
        title: "Qwen4-35B-A3B Uncensored",
        subtitle: "MoE, uncensored, the default",
        repo: "Chungulus/Qwen4-35B-A3B-Uncensored-MLX-4bit",
        approximateBytes: 33_850_000_000,
        drafterRepo: "unsloth/Qwen4-35B-A3B-MLX-4bit",
        drafterApproximateBytes: 544_000_000,
        drafterFiles: ["config.json", "model-mtp.safetensors"],
        contextLimit: 131_072,
        bestFor: "the default: code, agent work, up to 128k tokens; uncensored",
        drafterKind: .mtpHead)

    /// The cap of the five entries that came back on 2026-12-17. They ran uncapped before
    /// they left, and nobody has measured their footprint per thousand tokens since, so this
    /// is Qwen4's ceiling borrowed as an upper bound, not a number that keeps any of them
    /// inside a memory budget. A machine short on memory should stay well under it.
    private static let restoredContextLimit = 131_072

    /// The previous generation of the default, and the strong model for a machine that has
    /// no room for Qwen4: 19.6 GB of weights against 33.9, and the only entry the low-memory
    /// mode runs. A MoE that reads ~3B of its 35B parameters per token, so even its plain
    /// decode (106-109 tok/s) beats what the dense 27B reaches with speculation.
    ///
    /// Speculation used to buy only 1.1x here (86.2 -> 95 tok/s, 3.74 accepted per round),
    /// because the drafter was trained against the original weights and this is an
    /// abliterated variant of them. The kernel and chain-by-default work since then moved
    /// it to 225-230 tok/s at 9.27 accepted per round - 2.1x.
    ///
    /// The pairing below is tuned for an agent, and that is a trade rather than a free win.
    /// Measured on 2026-10-04, interleaved runs, spread under 1% within each configuration:
    ///
    ///                                   agent    short code   long ctx   prose
    ///     z-lab DFlash 1, block 16      84.8     184.9        65.8       110.8  tok/s
    ///     incoai DFlash 2 at 4 bits     97.8     201.7        73.5       100.2
    ///
    /// "agent" is 5.3k tokens of this repository's own source with a request to write code
    /// against it - the shape an agent actually sends. DFlash 2 wins it by 15% and accepts
    /// more per round there (3.22 against 3.07), and loses prose by 10%. Prose is what an
    /// agent does not write.
    ///
    /// The drafter runs as published. Quantising it was measured and dropped: four bits
    /// beat bf16 on one agent prompt by 6% and lost to it on another by 5%, and a round of
    /// the stand kept bf16 over four bits and then eight bits over bf16, each at P=1.00.
    /// That is the signature of noise, not of a knob. What the experiment did settle is
    /// that the round is not bound by the drafter's bytes: four bits leave a quarter of
    /// them, and dropping the other three quarters produced no consistent gain in either
    /// direction. What that rules out is the drafter's weight traffic. It does not
    /// establish what the cost *is* - that needs a per-round decomposition, which nothing
    /// here measures yet.
    ///
    /// The width is the knob that matters here and it is not in this file. At cap 3 the
    /// agent workload runs 117.7-118.9 tok/s against 86.6-88.4 at the default, +36%, while
    /// short code falls from 221-229 to 154-157. The drafter accepts about three tokens
    /// over a long context and drafts seven, so four verified rows a round are thrown
    /// away; on a short templated prompt it accepts six and the same narrowing throws the
    /// speedup away instead. Neither the cap nor the generator's gate reads the context
    /// length, which is what would let both workloads have it.
    static let uncensoredMoE = ModelSpec(
        id: "uncensored-moe",
        title: "Qwen3.6-35B-A3B Uncensored",
        subtitle: "MoE, uncensored, 20 GB, low-memory mode",
        repo: "froggeric/Qwen3.6-35B-A3B-Uncensored-Heretic-MLX-4bit",
        approximateBytes: 19_600_000_000,
        drafterRepo: "incoai/Qwen3.6-35B-A3B-DFlash2",
        drafterApproximateBytes: 1_053_000_000,
        contextLimit: restoredContextLimit,
        bestFor: "code and agent work where Qwen4 does not fit in memory; fastest on code (200+ tok/s with speculation)",
        lowMemory: true)

    private static let dflash2_27B = "incoai/Qwen3.8-27B-DFlash2"

    /// The dense 27B, 16 GB: slower than either MoE and behind Qwen4 on agent benchmarks,
    /// kept for careful prose and for machines where 16 GB is what there is. Four rows share
    /// two copies of the weights: this ablated one, and the stock one under three helpers.
    static let uncensored = ModelSpec(
        id: "uncensored",
        title: "Qwen3.8-27B Uncensored",
        subtitle: "uncensored",
        repo: "orcarouter/Qwen3.8-27B-Uncensored-MLX",
        approximateBytes: 16_100_000_000,
        drafterRepo: dflash2_27B,
        drafterApproximateBytes: 3_800_000_000,
        contextLimit: restoredContextLimit,
        bestFor: "careful writing and reasoning when speed matters less; uncensored")

    static let stock = ModelSpec(
        id: "stock",
        title: "Qwen3.8-27B",
        subtitle: "stock",
        repo: "mlx-community/Qwen3.8-27B-4bit",
        approximateBytes: 16_000_000_000,
        drafterRepo: dflash2_27B,
        drafterApproximateBytes: 3_700_000_000,
        contextLimit: restoredContextLimit,
        bestFor: "careful writing and reasoning when speed matters less")

    /// The same Qwen3.8-27B with NVIDIA's external draft instead of DFlash 2: a complete
    /// Qwen3.5-4B trained on the target's outputs, drafting one token per forward.
    ///
    /// It guesses far better and each round costs more. Greedy, measured 2026-11-18 on the
    /// same target, accepted per round (deterministic, independent of machine load):
    ///
    ///                         code    prose   README summary
    ///     DFlash 2            5.94    1.70    2.70
    ///     NVIDIA, 7 drafts    7.00    2.75    2.81
    ///     NVIDIA, 15 drafts  15.00    3.00    3.40
    ///
    /// The draft costs ~0.45 of a verify per round against ~0.23 for DFlash's single block
    /// forward. Decode tok/s, three interleaved runs each, spread under 10%:
    ///
    ///                         code          prose
    ///     DFlash 2            61.6-62.9     19.6-21.1
    ///     NVIDIA, 7 drafts    44.7-49.2     21.3-24.9
    ///     NVIDIA, 15 drafts   53.2-54.9     13.0-14.3
    ///
    /// So DFlash stays the default and wins code; this entry is ~12% faster on prose. Seven
    /// drafts (one tile of the small-M verify kernel) is what runs here. Published bf16,
    /// quantised to 4 bits at load.
    static let stockNvidiaDraft = ModelSpec(
        id: "stock-nvidia-draft",
        title: "Qwen3.8-27B · NVIDIA draft",
        subtitle: "stock, NVIDIA 4B draft",
        repo: "mlx-community/Qwen3.8-27B-4bit",
        approximateBytes: 16_000_000_000,
        drafterRepo: "nvidia/Qwen3.5-4B-Qwen3.8-27B-Draft",
        drafterApproximateBytes: 8_430_000_000,
        contextLimit: restoredContextLimit,
        bestFor: "prose and reasoning with the 27B; higher draft acceptance than DFlash 2",
        drafterKind: .external)

    /// Qwen3.8-27B with harness-hub's pi adapter: a LoRA (r 32) trained with RL as the
    /// model behind the pi coding agent, thinking off. They report SWE-bench Pro hard 51
    /// 29% -> 63% and Terminal-Bench 2.1 40% -> 56% under pi, with half the tool calls -
    /// measured on bf16 weights; on these 4-bit ones the effect is not re-measured. Here
    /// it visibly changes the answers (terse, command-first); plain decode ran 18.0 against
    /// 20.6 tok/s without it, on a contended GPU.
    static let pi = ModelSpec(
        id: "pi",
        title: "Qwen3.8-27B pi",
        subtitle: "coding agent adapter",
        repo: "mlx-community/Qwen3.8-27B-4bit",
        approximateBytes: 16_000_000_000,
        drafterRepo: dflash2_27B,
        drafterApproximateBytes: 3_700_000_000,
        contextLimit: restoredContextLimit,
        bestFor: "the pi coding agent and terminal work: fewer tool calls; keep thinking off",
        adapterRepo: "harness-hub/Qwen3.8-27B-pi-adapted",
        adapterApproximateBytes: 638_000_000)

    /// The default's weights with harness-hub's pi adapter for Qwen4-35B-A3B: a LoRA (r 32,
    /// alpha 64) on q, k, v and o of the ten full-attention layers, trained with RL as the
    /// model behind the pi coding agent. On feynt-agent-bench (30 tasks, these 4-bit
    /// weights, one run each, 2026-12-19) it solved as many tasks with 19% fewer output
    /// tokens under Feynt's agent, and 29 against 28 under pi. The Metal decoder adds the
    /// adapter in its projections, so it decodes at the base model's speed.
    static let qwen4Pi = ModelSpec(
        id: "qwen4-pi",
        title: "Qwen4-35B-A3B pi",
        subtitle: "uncensored, coding agent adapter",
        repo: qwen4Uncensored.repo,
        approximateBytes: qwen4Uncensored.approximateBytes,
        drafterRepo: qwen4Uncensored.drafterRepo,
        drafterApproximateBytes: qwen4Uncensored.drafterApproximateBytes,
        drafterFiles: qwen4Uncensored.drafterFiles,
        contextLimit: qwen4Uncensored.contextLimit,
        bestFor: "agent work in pi or feynt: shorter replies, fewer tool calls",
        drafterKind: .mtpHead,
        adapterRepo: "harness-hub/Qwen4-35B-A3B-pi-adapted",
        adapterApproximateBytes: 28_700_000)

    /// Neutrino-2, Fermion Research's packed 26B MoE: 24 layers, twelve of them run three
    /// times, in 4.8 GB. The one model here with a MoE's judgement in a small model's memory:
    /// 26 of 30 tasks on feynt-agent-bench against 26-28 for Qwen4-35B, in a 6.4 GB process.
    ///
    /// MLX cannot read the weights. Fermion's Metal library runs them, and ``FeyntNeutrino``
    /// does everything around it. M3 Max: 66-69 tok/s one token at a time, 75 on Russian and
    /// 90-144 on English and code with its draft head; prompts read at 640 tok/s.
    static let neutrino = ModelSpec(
        id: "neutrino-2",
        title: "Neutrino-2",
        subtitle: "26B MoE in 5 GB, for 16-24 GB Macs",
        repo: "FermionResearch/Neutrino-2",
        approximateBytes: 4_868_000_000,
        drafterRepo: "FermionResearch/Neutrino-2-Draft",
        drafterApproximateBytes: 137_600_000,
        drafterFiles: ["config.json", NeutrinoEngine.draftFile, "LICENSE.md", "NOTICE"],
        contextLimit: 65_536,
        bestFor: "code and agent work in under 8 GB of memory, up to 64k tokens; text only",
        files: ["config.json", "tokenizer.json", NeutrinoEngine.weightsFile, "LICENSE.md", "NOTICE"],
        engine: .neutrino,
        license: ModelLicense(
            name: "Fermion Community License 1.1",
            summary: "Free for personal use, research and organisations with under US$1M in both yearly revenue "
                + "and funding; commercial use there needs a free registration with Fermion. Larger "
                + "organisations need a commercial licence.",
            url: URL(string: "https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md")!,
            attribution: "Powered by Neutrino, Fermion Research"),
        revision: "8b242b071c7ff77d34a57c42deb4450d36ce7c27",
        drafterRevision: "3fe722ca90d186221731f2a438c72f28e44756d3",
        checksums: [
            NeutrinoEngine.weightsFile: "08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2",
            NeutrinoEngine.draftFile: "3e9c7f4fd60bd39d76e811ddfdb32371c8b693ee0a0947aad8f2c3b00f40ac69",
            "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
        ])

    static let defaultModel = qwen4Uncensored

    static let all: [ModelSpec] = [
        qwen4Uncensored, qwen4Pi, uncensoredMoE, uncensored, stock, stockNvidiaDraft, pi, neutrino, small, tiny,
    ]

    // MARK: - What this Mac can run

    enum Fit {
        case fits, tight, tooLarge

        /// Shown beside a model that will not run well; nothing for one that will.
        var warning: String? {
            switch self {
            case .fits: return nil
            case .tight: return "tight on this Mac"
            case .tooLarge: return "too large for this Mac"
            }
        }
    }

    /// How a model sits in `memory` bytes of RAM.
    ///
    /// An estimate: the weights plus 3 GB for the process and a working context, which is
    /// what the 4B (6.3 GB at 36k tokens) and Neutrino-2 (6.4 GB) measured, or less. Past
    /// about 70% of memory the GPU's share runs out or other apps are pushed to swap.
    static func fit(_ spec: ModelSpec, memory: Int64) -> Fit {
        let share = Double(spec.totalApproximateBytes + 3_000_000_000) / Double(max(memory, 1))
        return share <= 0.70 ? .fits : share <= 0.90 ? .tight : .tooLarge
    }

    /// The strongest model that fits: Qwen4 from 64 GB, Qwen3.6 from 32, Neutrino-2 from 16
    /// and the 2B below. Before macOS 15, which Neutrino-2 needs, the 4B takes its place.
    static func recommended(memory: Int64, neutrinoRuns: Bool = NeutrinoEngine.isSupported) -> ModelSpec {
        let candidates = [qwen4Uncensored, uncensoredMoE] + (neutrinoRuns ? [neutrino] : []) + [small]
        return candidates.first { fit($0, memory: memory) == .fits } ?? tiny
    }

    /// The model the low-memory mode can run, or `nil` while the catalog has none.
    static var lowMemoryModel: ModelSpec? { all.first(where: \.lowMemory) }

    static func model(id: String) -> ModelSpec? {
        all.first { $0.id == id }
    }
}

/// Finds a repo on disk before deciding anything needs downloading.
enum ModelResolver {
    static let downloadStatusFile = ".feynt-download"
    static let completeDownload = Data("complete".utf8)

    /// A directory counts as an installed model when it has a config and at least one
    /// nonempty weight file and no incomplete download.
    ///
    /// The size test is the whole point. A download that died left `model.safetensors` at
    /// zero length, this returned true, and the app decided the model was installed - so it
    /// never offered to fetch it again. Roman's machine sat at 14 KB on disk, which is the
    /// JSON files and an empty shard, with no way to retry.
    static func isInstalled(_ directory: URL) -> Bool {
        let fm = FileManager.default
        // An adapter has its own config name and no `config.json`.
        guard fm.fileExists(atPath: directory.appending(path: "config.json").path)
            || fm.fileExists(atPath: directory.appending(path: "adapter_config.json").path)
        else { return false }
        guard let entries = try? fm.contentsOfDirectory(atPath: directory.path) else { return false }
        if entries.contains(downloadStatusFile) {
            let status = try? Data(contentsOf: directory.appending(path: downloadStatusFile))
            guard status == completeDownload else { return false }
        } else {
            // Older downloads left an unpromoted .part file after a shard failed.
            let names = Set(entries)
            guard !entries.contains(where: { name in
                name.hasSuffix(".safetensors.part") && !names.contains(String(name.dropLast(".part".count)))
            }) else { return false }
        }
        return entries.contains { name in
            guard name.hasSuffix(".safetensors") || name.hasSuffix(".weights") else { return false }
            let size = (try? fm.attributesOfItem(atPath: directory.appending(path: name).path)[.size]) as? Int64
            return (size ?? 0) > 0
        }
    }

    /// Candidate locations, most specific first. `recordedLocation` is where a previous
    /// download by this app landed (the Hugging Face client picks its own cache root, so we
    /// remember the URL it returned rather than guessing it).
    static func candidates(for spec: ModelSpec) -> [URL] {
        var result: [URL] = []
        if let recorded = recordedLocation(for: spec.repo) {
            result.append(recorded)
        }
        result.append(Paths.modelsRoot.appending(path: spec.directoryName, directoryHint: .isDirectory))
        result.append(
            Paths.home.appending(
                path: ".cache/huggingface/models/\(spec.repo)", directoryHint: .isDirectory))
        return result
    }

    static func installedLocation(for spec: ModelSpec) -> URL? {
        candidates(for: spec).first(where: isInstalled)
    }

    static func isPresent(_ spec: ModelSpec) -> Bool {
        installedLocation(for: spec) != nil
    }

    /// Folders in the app's models directory that no catalog entry - model, drafter or
    /// adapter - claims: what a dropped model leaves behind after an update.
    static func unclaimedFolders() -> [URL] {
        let claimed = Set(ModelCatalog.all.flatMap(\.artifacts).map(\.directoryName))
        let entries = (try? FileManager.default.contentsOfDirectory(
            at: Paths.modelsRoot, includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles])) ?? []
        return entries
            .filter { url in
                (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
                    && !claimed.contains(url.lastPathComponent)
            }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    // MARK: - Remembering download destinations

    private static let recordKey = "downloadedModelLocations"

    static func recordLocation(_ url: URL, for repo: String) {
        var map = UserDefaults.standard.dictionary(forKey: recordKey) as? [String: String] ?? [:]
        map[repo] = url.path
        UserDefaults.standard.set(map, forKey: recordKey)
    }

    /// Forgets where a repository was downloaded to. Needed when its files are deleted:
    /// a remembered path outlives them and would answer for a directory that is gone.
    static func forgetLocation(for repo: String) {
        var map = UserDefaults.standard.dictionary(forKey: recordKey) as? [String: String] ?? [:]
        map[repo] = nil
        UserDefaults.standard.set(map, forKey: recordKey)
    }

    /// Forgets every remembered download that lived in `folder`, for a folder deleted
    /// without knowing which repository it held.
    static func forgetLocations(at folder: URL) {
        var map = UserDefaults.standard.dictionary(forKey: recordKey) as? [String: String] ?? [:]
        let target = folder.standardizedFileURL.path
        map = map.filter { URL(fileURLWithPath: $0.value).standardizedFileURL.path != target }
        UserDefaults.standard.set(map, forKey: recordKey)
    }

    static func recordedLocation(for repo: String) -> URL? {
        guard let map = UserDefaults.standard.dictionary(forKey: recordKey) as? [String: String],
              let path = map[repo]
        else { return nil }
        return URL(fileURLWithPath: path, isDirectory: true)
    }
}
