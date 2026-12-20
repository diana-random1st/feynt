import XCTest
@testable import FeyntComputerCore

final class SettleTrackerTests: XCTestCase {

    private let plan = SettleTracker.Plan(recheckWaits: [.milliseconds(150), .milliseconds(250), .milliseconds(500)],
                                          quiet: .milliseconds(100), cap: .milliseconds(1000))

    private func ms(_ value: Int) -> Duration { .milliseconds(value) }

    func testAChangeOnTheFirstLookIsTakenAsIs() {
        var tracker = SettleTracker(baseline: 1, plan: plan)
        XCTAssertEqual(tracker.record(fingerprint: 2, at: ms(150)), .finish(.changed))
        XCTAssertEqual(tracker.reads, 1)
    }

    func testScreensThatCantBeComparedUseTheFirstLook() {
        var noFingerprint = SettleTracker(baseline: 1, plan: plan)
        XCTAssertEqual(noFingerprint.record(fingerprint: nil, at: ms(150)), .finish(.unknown))
        var noBaseline = SettleTracker(baseline: nil, plan: plan)
        XCTAssertEqual(noBaseline.record(fingerprint: 1, at: ms(150)), .finish(.unknown))
    }

    func testAnUnchangedScreenIsLookedAtOnAGrowingScheduleUntilTheCap() {
        var tracker = SettleTracker(baseline: 1, plan: plan)
        XCTAssertEqual(tracker.record(fingerprint: 1, at: ms(200)), .wait(ms(150)))
        XCTAssertEqual(tracker.record(fingerprint: 1, at: ms(360)), .wait(ms(250)))
        XCTAssertEqual(tracker.record(fingerprint: 1, at: ms(620)), .wait(ms(380)), "clipped to the cap")
        XCTAssertEqual(tracker.record(fingerprint: 1, at: ms(1010)), .finish(.unchanged))
        XCTAssertEqual(tracker.reads, 4)
    }

    func testTheLastWaitRepeats() {
        let long = SettleTracker.Plan(recheckWaits: [ms(10), ms(20)], quiet: nil, cap: ms(1000))
        var tracker = SettleTracker(baseline: 1, plan: long)
        XCTAssertEqual(tracker.record(fingerprint: 1, at: ms(0)), .wait(ms(10)))
        XCTAssertEqual(tracker.record(fingerprint: 1, at: ms(10)), .wait(ms(20)))
        XCTAssertEqual(tracker.record(fingerprint: 1, at: ms(30)), .wait(ms(20)))
    }

    func testALateChangeWaitsForTwoMatchingLooks() {
        var tracker = SettleTracker(baseline: 1, plan: plan)
        XCTAssertEqual(tracker.record(fingerprint: 1, at: ms(200)), .wait(ms(150)))
        XCTAssertEqual(tracker.record(fingerprint: 2, at: ms(360)), .wait(ms(100)), "first change: wait for quiet")
        XCTAssertEqual(tracker.record(fingerprint: 3, at: ms(470)), .wait(ms(100)), "still moving")
        XCTAssertEqual(tracker.record(fingerprint: 3, at: ms(580)), .finish(.changed))
    }

    func testAScreenThatKeepsMovingStopsAtTheCap() {
        var tracker = SettleTracker(baseline: 1, plan: plan)
        _ = tracker.record(fingerprint: 1, at: ms(200))
        XCTAssertEqual(tracker.record(fingerprint: 2, at: ms(950)), .wait(ms(50)), "clipped to the cap")
        XCTAssertEqual(tracker.record(fingerprint: 3, at: ms(1005)), .finish(.changed))
    }

    func testWithoutQuietALateChangeFinishesAtOnce() {
        let doneCheck = SettleTracker.Plan(recheckWaits: [ms(150)], quiet: nil, cap: ms(1500))
        var tracker = SettleTracker(baseline: 1, plan: doneCheck)
        XCTAssertEqual(tracker.record(fingerprint: 1, at: ms(150)), .wait(ms(150)))
        XCTAssertEqual(tracker.record(fingerprint: 2, at: ms(320)), .finish(.changed))
    }

    func testAGoalReplacesTheFingerprintComparison() {
        let doneCheck = SettleTracker.Plan(recheckWaits: [ms(150)], quiet: nil, cap: ms(1500))
        var tracker = SettleTracker(baseline: 1, plan: doneCheck)
        XCTAssertEqual(tracker.record(fingerprint: nil, at: ms(150), goalMet: false), .wait(ms(150)),
                       "an app still opening: keep looking even without a fingerprint")
        XCTAssertEqual(tracker.record(fingerprint: 1, at: ms(320), goalMet: true), .finish(.changed))
    }

    func testNoRechecksMeansTheFirstLookIsFinal() {
        var tracker = SettleTracker(baseline: 1, plan: SettleTracker.Plan(recheckWaits: [], quiet: ms(100), cap: ms(1000)))
        XCTAssertEqual(tracker.record(fingerprint: 1, at: ms(150)), .finish(.unchanged))
    }

    func testAFirstLookPastTheCapIsFinal() {
        var tracker = SettleTracker(baseline: 1, plan: plan)
        XCTAssertEqual(tracker.record(fingerprint: 1, at: ms(1200)), .finish(.unchanged))
    }

    func testTheTreeCantShowPixelOnlyEffects() {
        let click = Action.click(.element(3), button: .left, count: 1, modifiers: [])
        let pointClick = Action.click(.point(CGPoint(x: 400, y: 300)), button: .left, count: 1, modifiers: [])
        XCTAssertTrue(SettleTracker.treeCanShowEffect(of: [click], actedOnSparseScreen: false))
        XCTAssertTrue(SettleTracker.treeCanShowEffect(of: [pointClick, .key([KeyCombo(key: "return")])], actedOnSparseScreen: false))
        XCTAssertFalse(SettleTracker.treeCanShowEffect(of: [click, pointClick], actedOnSparseScreen: false), "a canvas click")
        XCTAssertFalse(SettleTracker.treeCanShowEffect(of: [.drag(from: .element(1), to: .element(2))], actedOnSparseScreen: false))
        XCTAssertFalse(SettleTracker.treeCanShowEffect(of: [click], actedOnSparseScreen: true), "pixels matter on a sparse screen")
    }

    func testWhichBatchesAreWorthLookingAgainFor() {
        let click = Action.click(.element(3), button: .left, count: 1, modifiers: [])
        let copy = Action.key([KeyCombo(modifiers: [.command], key: "c")])
        XCTAssertTrue(SettleTracker.expectsVisibleChange([click]))
        XCTAssertTrue(SettleTracker.expectsVisibleChange([.type("hi")]))
        XCTAssertTrue(SettleTracker.expectsVisibleChange([.open("Safari")]))
        XCTAssertTrue(SettleTracker.expectsVisibleChange([.key([KeyCombo(key: "return")])]))
        XCTAssertTrue(SettleTracker.expectsVisibleChange([copy, click]))
        XCTAssertFalse(SettleTracker.expectsVisibleChange([]))
        XCTAssertFalse(SettleTracker.expectsVisibleChange([.move(.element(3))]))
        XCTAssertFalse(SettleTracker.expectsVisibleChange([copy]))
        XCTAssertFalse(SettleTracker.expectsVisibleChange([.wait(milliseconds: 100), .say("hi")]))
    }
}

final class ScreenshotDecisionTests: XCTestCase {

    private let empty = ScreenObservation(appName: "Game", canvas: .unknown)
    private let rich = ScreenObservation(appName: "Mail", canvas: .unknown, elements: (1...20).map {
        UIElementInfo(id: $0, role: "AXButton", label: "B\($0)", frame: .zero)
    })
    private let sparse: ScreenshotDecision = .ifNeeded { $0.elements.count < 12 }

    func testFixedDecisionsCaptureAlongsideTheWalkOnly() {
        XCTAssertTrue(ScreenshotDecision.always.captureAlongsideWalk(treeWillBeEmpty: false, recordingAllowed: true,
                                                                     emptyScreen: self.empty))
        XCTAssertFalse(ScreenshotDecision.never.captureAlongsideWalk(treeWillBeEmpty: true, recordingAllowed: true,
                                                                     emptyScreen: self.empty))
        XCTAssertFalse(ScreenshotDecision.always.captureAfterWalk(empty, cancelled: false))
        XCTAssertFalse(ScreenshotDecision.never.captureAfterWalk(empty, cancelled: false))
    }

    func testAScreenSureToBeEmptyIsCapturedAlongsideTheWalk() {
        XCTAssertTrue(sparse.captureAlongsideWalk(treeWillBeEmpty: true, recordingAllowed: true, emptyScreen: self.empty))
        let enough: ScreenshotDecision = .ifNeeded { _ in false }
        XCTAssertFalse(enough.captureAlongsideWalk(treeWillBeEmpty: true, recordingAllowed: true, emptyScreen: self.empty))
    }

    func testATreeStillToBeReadIsDecidedAfterTheWalk() {
        let mustNotAsk: ScreenshotDecision = .ifNeeded { _ in
            XCTFail("decided before the tree was read")
            return true
        }
        XCTAssertFalse(mustNotAsk.captureAlongsideWalk(treeWillBeEmpty: false, recordingAllowed: true, emptyScreen: self.empty))
        XCTAssertTrue(sparse.captureAfterWalk(empty, cancelled: false), "a sparse tree gets a screenshot after the walk")
        XCTAssertFalse(sparse.captureAfterWalk(rich, cancelled: false), "a rich tree doesn't")
    }

    func testNoCaptureWithoutScreenRecordingOrAfterCancelling() {
        let mustNotAsk: ScreenshotDecision = .ifNeeded { _ in
            XCTFail("asked although no screenshot can be taken")
            return true
        }
        XCTAssertFalse(mustNotAsk.captureAlongsideWalk(treeWillBeEmpty: true, recordingAllowed: false, emptyScreen: self.empty))
        var denied = empty
        denied.screenRecordingAvailable = false
        XCTAssertFalse(mustNotAsk.captureAfterWalk(denied, cancelled: false))
        XCTAssertFalse(mustNotAsk.captureAfterWalk(empty, cancelled: true))
        var shot = empty
        shot.screenshotJPEG = Data([0xFF])
        XCTAssertFalse(mustNotAsk.captureAfterWalk(shot, cancelled: false), "already has one")
    }
}
