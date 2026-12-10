import Foundation
import Testing

@testable import Feynt

@Suite struct UpdateCheckerTests {
    @Test @MainActor func theReleasePageNamesTheVersion() {
        let page = URL(string: "https://github.com/diana-random1st/feynt/releases/tag/v0.10.1")!
        #expect(UpdateChecker.release(at: page) == AvailableUpdate(version: "0.10.1", page: page))
    }

    @Test @MainActor func anythingElseIsNotARelease() {
        for text in [
            "https://github.com/diana-random1st/feynt/releases",
            "https://github.com/login?return_to=%2Freleases%2Ftag%2Fv9.9.9",
            "https://example.com/diana-random1st/feynt/releases/tag/v9.9.9",
            "https://github.com/diana-random1st/feynt/releases/tag/nightly",
            "https://github.com/diana-random1st/feynt/releases/tag/v",
        ] {
            #expect(UpdateChecker.release(at: URL(string: text)!) == nil, "\(text)")
        }
    }

    @Test @MainActor func versionsCompareByNumber() {
        #expect(UpdateChecker.isVersion("0.10.0", newerThan: "0.9.9"))
        #expect(!UpdateChecker.isVersion("0.10.0", newerThan: "0.10.0"))
    }
}
