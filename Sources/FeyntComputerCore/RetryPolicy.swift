import Foundation

/// When a failed model request is worth sending again. Pure: `HTTPModelTransport.run` asks it after every
/// failure that happened before any visible text arrived (once text has streamed, a line of it may already
/// have run, so a failure then always ends the turn).
///
/// Retried: a pooled connection the server closed while idle (at once), connection and TLS setup failures,
/// 500/502/503/504/529 (also when reported inside the stream, like Anthropic's `overloaded_error`) and a
/// stream cut off before its end (after a short backoff), and 429 only when the server asks for a wait of
/// at most `maxRetryAfter`. Never retried: auth, billing and other 4xx errors, redirects, timeouts (the
/// request timeout is far longer than the budget) and being offline.
struct HTTPRetryPolicy: Sendable {
    enum Decision: Equatable, Sendable {
        case retry(after: Duration)
        case fail
    }

    /// Retries after the first attempt.
    var maxRetries = 2
    /// No retry starts once this much time has passed since the first attempt (including the wait).
    var budget: Duration = .seconds(6)
    /// The wait before each retry (the last entry repeats), scaled by `jitter`.
    var backoff: [Duration] = [.milliseconds(400), .milliseconds(1200)]
    /// The longest `Retry-After` a 429 may ask for and still be retried.
    var maxRetryAfter: Duration = .seconds(3)
    /// A factor applied to each backoff wait, so many clients don't retry in step.
    var jitter: @Sendable () -> Double = { .random(in: 0.8...1.2) }

    /// The policy for agent turns.
    static let standard = HTTPRetryPolicy()
    /// Never retries (Settings' Test button reports the first error as it is).
    static let none = HTTPRetryPolicy(maxRetries: 0)

    /// What to do after `failure`.
    /// - Parameters:
    ///   - retryAfter: The response's `Retry-After`, if it had one.
    ///   - attempt: Retries made so far (0 after the first attempt failed).
    ///   - elapsed: Time since the first attempt started.
    ///   - serverIsLocal: The server runs on this Mac: "can't connect" then means it isn't running.
    func decision(for failure: HTTPModelFailure, retryAfter: Duration?, attempt: Int, elapsed: Duration,
                  serverIsLocal: Bool = false) -> Decision {
        guard attempt < maxRetries else { return .fail }
        let delay: Duration
        switch failure {
        case let .transport(code):
            switch URLError.Code(rawValue: code) {
            case .networkConnectionLost:
                delay = .zero
            case .cannotConnectToHost where serverIsLocal:
                return .fail
            case .cannotConnectToHost, .secureConnectionFailed, .dnsLookupFailed:
                delay = backoffDelay(attempt)
            default:
                return .fail
            }
        case .truncated:
            delay = backoffDelay(attempt)
        case let .api(status, type, _, code):
            switch HTTPModelErrors.effectiveStatus(status: status, type: type, code: code) {
            case 500, 502, 503, 504, 529:
                delay = backoffDelay(attempt)
            case 429:
                guard let retryAfter, retryAfter <= maxRetryAfter else { return .fail }
                delay = max(retryAfter, .zero)
            default:
                return .fail
            }
        case .emptyReply, .invalidResponse, .invalidRequest, .redirected:
            return .fail
        }
        return elapsed + delay > budget ? .fail : .retry(after: delay)
    }

    private func backoffDelay(_ attempt: Int) -> Duration {
        guard let base = backoff.isEmpty ? nil : backoff[min(attempt, backoff.count - 1)] else { return .zero }
        return base * max(0, jitter())
    }

    /// A `Retry-After` header given in seconds (`"2"`, `"1.5"`). HTTP dates are ignored: servers use them
    /// for long waits, which are never retried anyway. Capped at a day, so a huge value can't overflow.
    static func retryAfter(header: String?) -> Duration? {
        guard let text = header?.trimmingCharacters(in: .whitespaces), let seconds = Double(text),
              seconds.isFinite, seconds >= 0 else { return nil }
        return .milliseconds(Int64((min(seconds, 86_400) * 1000).rounded()))
    }
}
