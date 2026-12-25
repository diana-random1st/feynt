// The draft scheduling of fermion-research 0.3.34 (Apache-2.0, Fermion Research), rewritten
// in Swift with a different index for the context drafter. See NOTICE.

import Foundation

/// What the draft head needs to weigh a longer draft against its cost.
struct DraftCost {
    var verifyMS: [Float]
    var scale: [Float]
    var offset: [Float]
    var stepMS: Float
    var pairStepMS: Float
    var minGain: Float
    var minGainSingle: Float
}

struct DraftAttempt {
    var stepMS: Double
    var firstConfidence: Double
}

/// Proposes what followed the last time these tokens appeared in the conversation.
///
/// Indexed by three tokens, which fit one integer exactly; longer matches are found by
/// comparing backwards from there. Adding a token is one dictionary write.
struct ContextDrafter {
    private(set) var tokens: [Int32] = []
    private var latest: [UInt64: Int32] = [:]
    /// For each position, the previous one that follows the same three tokens.
    private var earlier: [Int32] = []
    /// Falls below 1 after a proposal was refused; short matches are then ignored.
    private(set) var agreement = 1.0
    private var cooldown = 0

    private static let longest = 10
    private static let candidates = 16

    struct Match {
        var tokens: [Int32] = []
        var confidence: [Double] = []
        var length = 0
        var unanimous = false
    }

    private static func key(_ a: Int32, _ b: Int32, _ c: Int32) -> UInt64 {
        UInt64(a) << 40 | UInt64(b) << 20 | UInt64(c)
    }

    mutating func reset(_ new: [Int32]) {
        tokens = []
        latest = [:]
        earlier = []
        agreement = 1
        cooldown = 0
        extend(new[...])
    }

    mutating func extend(_ new: ArraySlice<Int32>) {
        for token in new {
            let position = tokens.count
            var previous: Int32 = -1
            if position >= 3 {
                let key = Self.key(tokens[position - 3], tokens[position - 2], tokens[position - 1])
                previous = latest.updateValue(Int32(position), forKey: key) ?? -1
            }
            tokens.append(token)
            earlier.append(previous)
        }
    }

    mutating func observe(accepted: Int) {
        if accepted == 0 {
            cooldown = 3
            agreement = 0.5
        } else {
            cooldown = accepted >= 2 ? 0 : max(0, cooldown - 1)
            agreement = cooldown == 0 ? 1 : 0.75
        }
    }

    /// What may follow `tokens` + `last`.
    func match(last: Int32, limit: Int) -> Match {
        let count = tokens.count
        guard limit > 0, count >= 2 else { return Match() }
        var position = latest[Self.key(tokens[count - 2], tokens[count - 1], last)].map(Int.init) ?? -1
        var best = 0
        var active: [Int] = []
        var walked = 0
        while position >= 0, walked < 64 {
            walked += 1
            var length = 3
            while length < Self.longest, position - length - 1 >= 0, count - length >= 0,
                tokens[position - length - 1] == tokens[count - length] { length += 1 }
            if length > best {
                best = length
                active = []
            }
            if length == best, active.count < Self.candidates { active.append(position) }
            position = Int(earlier[position])
        }
        guard best >= 3 else { return Match() }
        active.reverse()

        var out = Match(length: best)
        for step in 0 ..< limit {
            var votes: [Int32: Double] = [:]
            var total = 0.0
            for (rank, start) in active.enumerated() where start + step < count {
                let weight = 1 + 0.15 * Double(rank)
                votes[tokens[start + step], default: 0] += weight
                total += weight
            }
            guard let winner = votes.max(by: { ($0.value, $1.key) < ($1.value, $0.key) }) else { break }
            let share = winner.value / total
            if step == 0 { out.unanimous = share >= 0.999 }
            let prior = 1 - exp(-0.42 * (Double(best) + 0.5 * Double(step)))
            out.tokens.append(winner.key)
            out.confidence.append(min(0.98, max(0.05, share * prior * pow(0.94, Double(step)))))
            active.removeAll { $0 + step >= count || tokens[$0 + step] != winner.key }
        }
        let width: Int
        switch best {
        case 6...: width = out.unanimous ? 15 : 7
        case 4, 5: width = out.unanimous ? 4 : 3
        default: width = out.unanimous && agreement >= 0.999 ? 2 : 0
        }
        guard width > 0 else { return Match() }
        out.tokens = Array(out.tokens.prefix(width))
        out.confidence = Array(out.confidence.prefix(width))
        return out
    }
}

/// Learns what a verification pass costs on this Mac and how far the drafts can be trusted,
/// and picks the draft length with the best expected speed.
///
/// Costs are kept as ratios to a single step, because a Mac that slows down when warm slows
/// both alike.
struct DraftScheduler {
    static let minGain = 1.012
    static let minGainSingle = 1.035

    private(set) var stepMS = 19.6
    private var draftRatio = 1.55 / 19.6
    private var weights = [0.095, 0.038, -0.004, 0]
    private var covariance: [[Double]] = [
        [0.02, 0, 0, 0], [0, 0.01, 0, 0], [0, 0, 0.005, 0], [0, 0, 0, 0.05],
    ]
    private var observations = 0
    private var stepObservations = 0

    struct Calibration {
        var scale = [Double](repeating: 1, count: 16)
        var offset = [Double](repeating: 0, count: 16)

        func probability(_ raw: Double, depth: Int) -> Double {
            let index = min(depth, 15)
            return 1 / (1 + exp(-min(20, max(-20, scale[index] * Self.logit(raw) + offset[index]))))
        }

        mutating func learn(_ raw: Double, depth: Int, hit: Bool) {
            let index = min(depth, 15)
            let error = probability(raw, depth: depth) - (hit ? 1 : 0)
            scale[index] -= 0.035 * (error * Self.logit(raw) + 0.05 * (scale[index] - 1))
            offset[index] -= 0.035 * (error + 0.05 * offset[index])
            scale[index] = min(2, max(0.5, scale[index]))
            offset[index] = min(0.8, max(-0.8, offset[index]))
        }

        private static func logit(_ raw: Double) -> Double {
            let clamped = min(1 - 1e-5, max(1e-5, raw))
            return log(clamped / (1 - clamped))
        }
    }
    var head = Calibration()
    var context = Calibration()

    /// Forgets how far drafts could be trusted; what the Mac costs stays.
    mutating func startConversation(temperature: Float) {
        head = Calibration()
        context = Calibration()
        if temperature > 0.25 { head.offset = Array(repeating: -0.10, count: 16) }
    }

    /// Experts a pass over `count` tokens is expected to touch, of 128.
    private static func experts(_ count: Int) -> Double {
        guard count > 1 else { return 8 }
        return 128 * (1 - pow(120.0 / 128, 1 + 0.58 * pow(Double(count - 1), 0.74)))
    }

    private static func features(_ count: Int, _ length: Int, experts: Double) -> [Double] {
        [max(0, experts - 8), Double(count - 1), Double(length) / 1024, count > 4 ? 1 : 0]
    }

    private func ratio(_ count: Int, _ length: Int) -> Double {
        guard count > 1 else { return 1 }
        let features = Self.features(count, length, experts: Self.experts(count))
        return max(1.05, 1 + zip(weights, features).reduce(0) { $0 + $1.0 * $1.1 })
    }

    func verifyMS(_ count: Int, length: Int) -> Double { stepMS * ratio(count, length) }

    var draftStepMS: Double { stepMS * min(0.12, max(0.036, draftRatio)) }

    func cost(width: Int, length: Int) -> DraftCost {
        DraftCost(
            verifyMS: (1 ... width).map { Float(verifyMS($0, length: length)) },
            scale: head.scale.prefix(width).map { Float($0) }, offset: head.offset.prefix(width).map { Float($0) },
            stepMS: Float(draftStepMS), pairStepMS: Float(draftStepMS * 1.02),
            minGain: Float(Self.minGain), minGainSingle: Float(Self.minGainSingle))
    }

    mutating func observe(count: Int, length: Int, ms: Double, draftMS: Double?, experts: Double) {
        let ms = max(1, ms)
        if count <= 1 {
            let rate = stepObservations < 3 ? 0.5 : 0.25
            stepMS = stepObservations == 0 ? ms : (1 - rate) * stepMS + rate * ms
            stepObservations += 1
        } else {
            let implied = ms / ratio(count, length)
            stepMS = observations == 0 ? implied : 0.8 * stepMS + 0.2 * implied
            if stepObservations > 0 { learnRatio(Self.features(count, length, experts: experts), ms / max(stepMS, 1)) }
        }
        if let draftMS, draftMS > 0 {
            let rate = observations < 10 ? 0.2 : 0.08
            draftRatio = (1 - rate) * draftRatio + rate * draftMS / max(stepMS, 1)
        }
        observations += 1
    }

    /// One step of recursive least squares with forgetting.
    private mutating func learnRatio(_ features: [Double], _ observed: Double) {
        let keep = 0.97
        let projected = covariance.map { row in zip(row, features).reduce(0) { $0 + $1.0 * $1.1 } }
        let scale = keep + zip(features, projected).reduce(0) { $0 + $1.0 * $1.1 }
        let error = max(0.05, observed - 1) - zip(weights, features).reduce(0) { $0 + $1.0 * $1.1 }
        let bounds = [0.040 ... 0.180, 0.015 ... 0.250, -0.015 ... 0.008, -0.38 ... 0.15]
        for row in 0 ..< 4 {
            let moved = weights[row] + projected[row] / scale * error
            weights[row] = min(bounds[row].upperBound, max(bounds[row].lowerBound, moved))
            for column in 0 ..< 4 {
                covariance[row][column] = (covariance[row][column] - projected[row] / scale * projected[column]) / keep
            }
        }
    }

    /// The chain length with the best expected speed, zero when plain decoding wins.
    /// `survival` is the chance that each token and all before it are accepted.
    func bestLength(survival: [Double], draftMS: Double, length: Int, single: Double) -> (count: Int, speed: Double) {
        let plain = 1000 / verifyMS(1, length: length)
        var best = (count: 0, speed: plain)
        var expected = 1.0
        for (index, chance) in survival.enumerated() {
            expected += chance
            let speed = 1000 * expected / (draftMS + verifyMS(index + 2, length: length))
            if speed > plain * (index == 0 ? single : Self.minGain), speed > best.speed { best = (index + 1, speed) }
        }
        return best
    }

    /// The draft the context suggests, cut to the length that pays.
    func contextDraft(_ match: ContextDrafter.Match, anchor: Int32, length: Int) -> Draft? {
        guard match.length >= 3, let first = match.confidence.first, first >= 0.68 else { return nil }
        var survival: [Double] = []
        var chance = 1.0
        for (depth, raw) in match.confidence.enumerated() {
            chance *= context.probability(raw, depth: depth)
            survival.append(chance)
        }
        let best = bestLength(survival: survival, draftMS: 0.04, length: length, single: Self.minGain)
        guard best.count > 0 else { return nil }
        var draft = Draft(source: .context, tokens: [anchor] + match.tokens.prefix(best.count))
        draft.confidence = match.confidence.prefix(best.count).map { $0 }
        draft.expectedSpeed = best.speed
        return draft
    }
}
