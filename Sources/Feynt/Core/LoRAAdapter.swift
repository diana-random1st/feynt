import Foundation
import MLX
import MLXLLM
import MLXNN

/// A PEFT LoRA adapter applied at run time on top of 4-bit weights.
///
/// Not fused: requantising `W + BA` to four bits rounds away most of a small RL update,
/// which is the whole adapter. Not the library's `QLoRALinear` either: that rebuilds each
/// layer on the stock quantized matmul, so a target whose layers DFlash already swapped
/// for its small-M verify kernel would silently lose the kernel. ``AdaptedLinear`` calls
/// whatever layer was there and adds the low-rank branch, so the adapter must be applied
/// after the kernel swap - a later swap would replace the adapted layer and drop the
/// adapter without a word.
enum LoRAAdapter {
    enum Failure: LocalizedError {
        case unsupported(String)
        case missingModule(String)
        var errorDescription: String? {
            switch self {
            case .unsupported(let what): return "unsupported adapter: \(what)"
            case .missingModule(let path): return "the adapter targets \(path), which the model does not have"
            }
        }
    }

    /// Wraps every layer the adapter at `directory` targets. `prefix` maps PEFT's module
    /// paths onto the model's (PEFT names the VLM checkpoint's layout). Returns how many
    /// layers were adapted.
    @discardableResult
    static func apply(directory: URL, to model: Module, renaming prefix: (from: String, to: String)) throws -> Int {
        let scale = try scale(directory)
        let weights = try MLX.loadArrays(url: directory.appending(component: "adapter_model.safetensors"))
        var pairs: [String: (a: MLXArray?, b: MLXArray?)] = [:]
        for (key, value) in weights {
            var path = key.hasPrefix("base_model.model.") ? String(key.dropFirst("base_model.model.".count)) : key
            let isA = path.hasSuffix(".lora_A.weight"), isB = path.hasSuffix(".lora_B.weight")
            guard isA || isB else { continue }
            path = String(path.dropLast(".lora_A.weight".count))
            if path.hasPrefix(prefix.from) { path = prefix.to + path.dropFirst(prefix.from.count) }
            // PEFT stores A as [r, in] and B as [out, r]; the branch computes x·Aᵀ·Bᵀ.
            let matrix = value.transposed().asType(.bfloat16)
            if isA { pairs[path, default: (nil, nil)].a = matrix } else { pairs[path, default: (nil, nil)].b = matrix }
        }

        let modules = Dictionary(uniqueKeysWithValues: model.leafModules().flattened())
        var updates: [(String, Module)] = []
        for (path, pair) in pairs.sorted(by: { $0.key < $1.key }) {
            guard let a = pair.a, let b = pair.b else { throw Failure.unsupported("\(path) lacks lora_A or lora_B") }
            guard let layer = modules[path] as? QuantizedLinear else { throw Failure.missingModule(path) }
            updates.append((path, AdaptedLinear(layer, a: a, b: b, scale: scale)))
        }
        model.update(modules: ModuleChildren.unflattened(updates))
        eval(updates.map { ($0.1 as! AdaptedLinear).loraA })
        return updates.count
    }

    /// Qwen4: the adapter goes into the model beside its projections rather than around
    /// them, so the fused q/k/v projection and the Metal decoder keep serving it. Only the
    /// full-attention layers' q, k, v and o can take one. Returns how many projections
    /// were adapted.
    @discardableResult
    static func apply(directory: URL, to model: Qwen4ExpModel) throws -> Int {
        let scale = try scale(directory)
        let weights = try MLX.loadArrays(url: directory.appending(component: "adapter_model.safetensors"))
        var pairs: [String: (a: MLXArray?, b: MLXArray?)] = [:]
        for (key, value) in weights {
            let isA = key.hasSuffix(".lora_A.weight"), isB = key.hasSuffix(".lora_B.weight")
            guard isA || isB else { continue }
            let path = String(key.dropLast(".lora_A.weight".count))
            // PEFT's layout as is: A [r, in], B [out, r].
            if isA { pairs[path, default: (nil, nil)].a = value } else { pairs[path, default: (nil, nil)].b = value }
        }
        for (path, pair) in pairs.sorted(by: { $0.key < $1.key }) {
            guard let a = pair.a, let b = pair.b else { throw Failure.unsupported("\(path) lacks lora_A or lora_B") }
            // ...layers.<n>.self_attn.<projection>
            let parts = path.split(separator: ".")
            guard parts.count >= 4, parts[parts.count - 4] == "layers", parts[parts.count - 2] == "self_attn",
                let layer = Int(parts[parts.count - 3])
            else { throw Failure.missingModule(path) }
            do {
                try model.installAttentionLoRA(
                    layer: layer, projection: String(parts[parts.count - 1]), a: a, b: b, scale: scale)
            } catch {
                throw Failure.unsupported("\(path): \(error.localizedDescription)")
            }
        }
        return pairs.count
    }

    /// `alpha / r` from the adapter's config (`alpha / √r` for rsLoRA).
    private static func scale(_ directory: URL) throws -> Float {
        let configData = try Data(contentsOf: directory.appending(component: "adapter_config.json"))
        guard let config = try JSONSerialization.jsonObject(with: configData) as? [String: Any],
            (config["peft_type"] as? String)?.uppercased() == "LORA",
            let rank = config["r"] as? Int, let alpha = (config["lora_alpha"] as? NSNumber)?.floatValue
        else { throw Failure.unsupported("not a PEFT LoRA config") }
        if config["use_dora"] as? Bool == true { throw Failure.unsupported("DoRA") }
        return (config["use_rslora"] as? Bool == true) ? alpha / Float(rank).squareRoot() : alpha / Float(rank)
    }
}

/// A quantized layer plus a LoRA branch. Subclasses ``QuantizedLinear`` only so it fits the
/// model's `Linear`-typed slots; the forward goes through the wrapped layer, kernel and all.
final class AdaptedLinear: QuantizedLinear {
    let loraA: MLXArray
    let loraB: MLXArray
    private let scale: Float
    private let wrapped: (MLXArray) -> MLXArray

    init(_ layer: QuantizedLinear, a: MLXArray, b: MLXArray, scale: Float) {
        loraA = a
        loraB = b
        self.scale = scale
        wrapped = { layer($0) }
        super.init(
            weight: layer.weight, bias: layer.bias, scales: layer.scales, biases: layer.biases,
            groupSize: layer.groupSize, bits: layer.bits, mode: layer.mode)
        freeze(recursive: false)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        wrapped(x) + (matmul(matmul(x, loraA), loraB) * scale).asType(x.dtype)
    }
}
