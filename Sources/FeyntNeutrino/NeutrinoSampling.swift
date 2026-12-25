// The sampling and verification rules of fermion-research 0.3.34 (Apache-2.0, Fermion
// Research), rewritten in Swift. See NOTICE.

import Accelerate
import Foundation

struct Sampling {
    var temperature: Float
    var topP: Float
}

/// Token probabilities, only the ones that matter.
struct Distribution {
    private(set) var ids: [Int32] = []
    private(set) var weights: [Double] = []
    var isEmpty: Bool { ids.isEmpty }

    mutating func append(_ id: Int32, _ weight: Double) {
        ids.append(id)
        weights.append(weight)
    }

    func probability(of id: Int32) -> Double {
        ids.firstIndex(of: id).map { weights[$0] } ?? 0
    }

    func sample() -> Int32 {
        var rest = Double.random(in: 0 ..< 1) * weights.reduce(0, +)
        for (id, weight) in zip(ids, weights) {
            rest -= weight
            if rest < 0 { return id }
        }
        return ids.last ?? 0
    }

    func normalized() -> Distribution {
        let total = weights.reduce(0, +)
        var out = self
        if total > 0 { out.weights = weights.map { $0 / total } }
        return out
    }

    /// What is left of `self` once `other` was offered and refused; nil when nothing is.
    func residual(after other: Distribution) -> Distribution? {
        var out = Distribution()
        for (id, weight) in zip(ids, weights) {
            let rest = weight - other.probability(of: id)
            if rest > 0 { out.append(id, rest) }
        }
        return out.weights.reduce(0, +) > 1e-12 ? out.normalized() : nil
    }

    func without(_ refused: Set<Int32>) -> Distribution {
        guard !refused.isEmpty else { return self }
        var out = Distribution()
        for (id, weight) in zip(ids, weights) where !refused.contains(id) { out.append(id, weight) }
        return out.normalized()
    }

    /// The top-p distribution of one row of logits. Tokens more than 18 temperatures below
    /// the best one carry under 2e-8 of the mass together and are dropped before the sort.
    init(logits: UnsafePointer<Float>, sampling: Sampling, excluding excluded: Int32? = nil) {
        let count = NeutrinoToken.vocabulary
        var best: Float = 0
        vDSP_maxv(logits, 1, &best, vDSP_Length(count))
        if let excluded, logits[Int(excluded)] == best {
            best = -.infinity
            for index in 0 ..< count where index != Int(excluded) { best = max(best, logits[index]) }
        }
        let floor = best - 18 * sampling.temperature
        var found: [(id: Int32, weight: Double)] = []
        // Eight at a time: nearly every block has no candidate.
        let blocks = count / 8 * 8
        let raw = UnsafeRawPointer(logits)
        for start in stride(from: 0, to: blocks, by: 8) {
            let block = raw.loadUnaligned(fromByteOffset: start * 4, as: SIMD8<Float>.self)
            guard any(block .>= floor) else { continue }
            for lane in 0 ..< 8 where block[lane] >= floor { found.append((Int32(start + lane), Double(block[lane]))) }
        }
        for index in blocks ..< count where logits[index] >= floor {
            found.append((Int32(index), Double(logits[index])))
        }
        if let excluded { found.removeAll { $0.id == excluded } }
        for index in found.indices {
            found[index].weight = exp((found[index].weight - Double(best)) / Double(sampling.temperature))
        }
        found.sort { $0.weight > $1.weight }
        let total = found.reduce(0) { $0 + $1.weight }
        var covered = 0.0
        for item in found {
            append(item.id, item.weight / total)
            covered += item.weight / total
            if covered > Double(sampling.topP) { break }
        }
        self = normalized()
    }

    init() {}
}

/// Tokens proposed for one verification pass: a chain, or a tree when siblings were drafted.
struct Draft {
    enum Source { case head, context }

    var source: Source
    /// The last accepted token, then the proposals.
    var tokens: [Int32]
    /// Nil for a chain.
    var parents: [Int32]?
    var depths: [Int] = []
    var topChild: [Int] = []
    /// The head's belief in the likeliest child of each node.
    var confidence: [Double?] = []
    /// What each node's children were sampled from; nil when they were picked, not sampled.
    var proposals: [Distribution?] = []
    var expectedSpeed = 0.0

    init(source: Source, tokens: [Int32]) {
        self.source = source
        self.tokens = tokens
    }

    var isChain: Bool { parents?.enumerated().allSatisfy { Int($1) == $0 - 1 } ?? true }

    private func children(of node: Int) -> [Int] {
        guard let parents else { return node + 1 < tokens.count ? [node + 1] : [] }
        return parents.indices.filter { $0 > 0 && Int(parents[$0]) == node }
    }

    /// Follows the draft as long as it says what the model would have said. `path` are the
    /// nodes to keep, `emitted` the tokens that follow each of them.
    func acceptGreedy(argmax: [Int32]) -> (emitted: [Int32], path: [Int]) {
        var path = [0]
        var emitted: [Int32] = []
        while let node = path.last {
            emitted.append(argmax[node])
            guard let next = children(of: node).first(where: { tokens[$0] == argmax[node] }) else { break }
            path.append(next)
        }
        return (emitted, path)
    }

    /// The same for sampling: speculative rejection sampling over siblings drawn without
    /// replacement, so the reply is distributed exactly as without a draft.
    func acceptSampled(logits: UnsafePointer<Float>, sampling: Sampling) -> (emitted: [Int32], path: [Int]) {
        var path = [0]
        var emitted: [Int32] = []
        walk: while let node = path.last {
            var target = Distribution(logits: logits + node * NeutrinoToken.vocabulary, sampling: sampling)
            var refused: Set<Int32> = []
            for child in children(of: node) {
                let token = tokens[child]
                var point = Distribution()
                point.append(token, 1)
                let base = node < proposals.count ? proposals[node] : nil
                let offered = base?.without(refused) ?? point
                let chance = offered.probability(of: token)
                if chance > 0, .random(in: 0 ..< 1) < target.probability(of: token) / chance {
                    emitted.append(token)
                    path.append(child)
                    continue walk
                }
                guard let rest = target.residual(after: offered) else { break }
                target = rest
                refused.insert(token)
            }
            emitted.append(target.sample())
            break
        }
        return (emitted, path)
    }
}
