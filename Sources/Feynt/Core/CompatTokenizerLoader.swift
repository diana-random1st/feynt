import Foundation
import HuggingFace
import MLXHuggingFace
import MLXLMCommon
import Tokenizers

/// Loads a checkpoint's tokenizer from wherever it keeps the one swift-transformers reads.
///
/// Qwen4's official release puts its reference tokenizer (tiktoken, loaded through
/// `trust_remote_code`) at the top of the repository, and the `tokenizer.json` that every
/// Jinja-based stack reads in `tokenizer-compat/`, next to its own `tokenizer_config.json`.
/// mlx-community's conversions copy the compat files to the top; others keep Qwen's layout -
/// Chungulus's uncensored 4-bit among them - and the plain loader then fails on a missing
/// `tokenizer.json`. The whole compat folder is read, not its `tokenizer.json` beside the
/// top-level config: that config names the reference tokenizer class, which nothing here
/// implements.
struct CompatTokenizerLoader: TokenizerLoader {
    private let base: any TokenizerLoader = #huggingFaceTokenizerLoader()

    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        try await base.load(from: Self.tokenizerDirectory(for: directory))
    }

    /// The model directory itself when it carries `tokenizer.json`, else its
    /// `tokenizer-compat` folder when that one does.
    static func tokenizerDirectory(for model: URL) -> URL {
        let fm = FileManager.default
        if fm.fileExists(atPath: model.appending(path: "tokenizer.json").path) { return model }
        let compat = model.appending(path: "tokenizer-compat", directoryHint: .isDirectory)
        return fm.fileExists(atPath: compat.appending(path: "tokenizer.json").path) ? compat : model
    }
}
