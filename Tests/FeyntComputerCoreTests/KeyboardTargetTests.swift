import XCTest
@testable import FeyntComputerCore

final class KeyboardTargetTests: XCTestCase {
    private let own: Int32 = 100

    // MARK: - verdict

    func testNoPendingAppProceeds() {
        XCTAssertEqual(KeyboardTarget.verdict(pending: nil, front: 7, ownPID: own, deadlinePassed: false), .proceed)
        XCTAssertEqual(KeyboardTarget.verdict(pending: nil, front: nil, ownPID: own, deadlinePassed: true), .proceed)
    }

    func testMatchingFrontAppProceeds() {
        XCTAssertEqual(KeyboardTarget.verdict(pending: 42, front: 42, ownPID: own, deadlinePassed: false), .proceed)
        XCTAssertEqual(KeyboardTarget.verdict(pending: 42, front: 42, ownPID: own, deadlinePassed: true), .proceed)
    }

    func testFreefallInFrontWaitsThenRefuses() {
        XCTAssertEqual(KeyboardTarget.verdict(pending: 42, front: own, ownPID: own, deadlinePassed: false), .wait)
        XCTAssertEqual(KeyboardTarget.verdict(pending: 42, front: own, ownPID: own, deadlinePassed: true), .refuse)
    }

    func testOwnPIDNeverCountsAsTheTarget() {
        XCTAssertEqual(KeyboardTarget.verdict(pending: own, front: own, ownPID: own, deadlinePassed: false), .wait)
    }

    func testOtherAppWaitsThenRefusesAtDeadline() {
        XCTAssertEqual(KeyboardTarget.verdict(pending: 42, front: 7, ownPID: own, deadlinePassed: false), .wait)
        XCTAssertEqual(KeyboardTarget.verdict(pending: 42, front: 7, ownPID: own, deadlinePassed: true), .refuse)
    }

    func testUnreadableFrontAppWaits() {
        XCTAssertEqual(KeyboardTarget.verdict(pending: 42, front: nil, ownPID: own, deadlinePassed: false), .wait)
        XCTAssertEqual(KeyboardTarget.verdict(pending: 42, front: nil, ownPID: own, deadlinePassed: true), .refuse)
    }

    func testRefusalMessageNamesBothAppsAndAsksToLook() {
        let message = KeyboardTarget.refusalMessage(front: "Terminal", expected: "Notes")
        XCTAssertEqual(message, "keys not sent: Terminal is in front, not Notes; look again")
        XCTAssertTrue(KeyboardTarget.refusalMessage(front: nil, expected: "Notes").contains("another app is in front"))
    }

    // MARK: - Hold

    func testHoldEndsAtTheNextObservation() {
        let seen = Date(timeIntervalSince1970: 1_000)
        let hold = KeyboardTarget.Hold(pid: 42, name: "Notes", observationStamp: seen, generation: 3, setAt: 500)
        XCTAssertFalse(hold.isStale(observationStamp: seen, generation: 3, now: 501))
        XCTAssertTrue(hold.isStale(observationStamp: seen.addingTimeInterval(2), generation: 3, now: 501))
        XCTAssertTrue(hold.isStale(observationStamp: nil, generation: 3, now: 501))
    }

    func testHoldEndsWhenTheQueueIsCancelled() {
        let seen = Date(timeIntervalSince1970: 1_000)
        let hold = KeyboardTarget.Hold(pid: 42, name: "Notes", observationStamp: seen, generation: 3, setAt: 500)
        XCTAssertTrue(hold.isStale(observationStamp: seen, generation: 4, now: 501))
    }

    func testHoldWithoutAnyObservationLastsUntilOneArrives() {
        let hold = KeyboardTarget.Hold(pid: 42, name: "Notes", observationStamp: nil, generation: 0, setAt: 500)
        XCTAssertFalse(hold.isStale(observationStamp: nil, generation: 0, now: 501))
        XCTAssertFalse(hold.refused)
    }

    func testHoldExpiresForRunsThatNeverLookAgain() {
        // An instant command or a task that ended with `done` right after the `open`: no new
        // observation follows, but the hold must not refuse keys in a later task.
        let seen = Date(timeIntervalSince1970: 1_000)
        let hold = KeyboardTarget.Hold(pid: 42, name: "Notes", observationStamp: seen, generation: 3, setAt: 500)
        XCTAssertFalse(hold.isStale(observationStamp: seen, generation: 3, now: 500 + 5))
        XCTAssertTrue(hold.isStale(observationStamp: seen, generation: 3, now: 500 + KeyboardTarget.Hold.lifetime))
    }

    // MARK: - System dialogs

    func testUnseenGatekeeperDialogIsRefused() {
        XCTAssertTrue(KeyboardTarget.isUnseenSystemPrompt(frontBundle: "com.apple.coreservices.uiagent",
                                                         observedBundle: "com.apple.Safari"))
        XCTAssertTrue(KeyboardTarget.isUnseenSystemPrompt(frontBundle: "com.apple.UserNotificationCenter",
                                                         observedBundle: "com.apple.mail"))
        XCTAssertTrue(KeyboardTarget.isUnseenSystemPrompt(frontBundle: "com.apple.coreservices.uiagent",
                                                         observedBundle: nil))
    }

    func testSystemDialogTheModelSawIsAllowed() {
        XCTAssertFalse(KeyboardTarget.isUnseenSystemPrompt(frontBundle: "com.apple.coreservices.uiagent",
                                                          observedBundle: "com.apple.coreservices.uiagent"))
        XCTAssertFalse(KeyboardTarget.isUnseenSystemPrompt(frontBundle: "com.apple.UserNotificationCenter",
                                                          observedBundle: "com.apple.usernotificationcenter"))
    }

    func testOrdinaryAppsAndSecurityAgentAreNotSystemPrompts() {
        XCTAssertFalse(KeyboardTarget.isUnseenSystemPrompt(frontBundle: "com.apple.Terminal", observedBundle: "com.apple.Safari"))
        XCTAssertFalse(KeyboardTarget.isUnseenSystemPrompt(frontBundle: "com.apple.SecurityAgent", observedBundle: "com.apple.Safari"))
        XCTAssertFalse(KeyboardTarget.isUnseenSystemPrompt(frontBundle: nil, observedBundle: "com.apple.Safari"))
    }

    func testSystemPromptMessageAsksToLook() {
        XCTAssertTrue(KeyboardTarget.systemPromptMessage(front: "CoreServicesUIAgent").hasSuffix("look again"))
        XCTAssertTrue(KeyboardTarget.systemPromptMessage(front: nil).hasPrefix("keys not sent"))
    }

    // MARK: - expectedAppVerdict

    func testTheAppTheModelSawTakesKeys() {
        XCTAssertEqual(KeyboardTarget.expectedAppVerdict(front: 7, ownPID: own, allowed: [7], deadlinePassed: false), .proceed)
    }

    /// The user switched to another app while the model was thinking: keys go nowhere.
    func testAnAppTheModelDidNotSeeIsRefusedAtOnce() {
        XCTAssertEqual(KeyboardTarget.expectedAppVerdict(front: 9, ownPID: own, allowed: [7], deadlinePassed: false), .refuse)
    }

    func testOwnPanelOrUnreadableFrontWaitsThenRefuses() {
        XCTAssertEqual(KeyboardTarget.expectedAppVerdict(front: own, ownPID: own, allowed: [own], deadlinePassed: false), .wait)
        XCTAssertEqual(KeyboardTarget.expectedAppVerdict(front: nil, ownPID: own, allowed: [7], deadlinePassed: false), .wait)
        XCTAssertEqual(KeyboardTarget.expectedAppVerdict(front: nil, ownPID: own, allowed: [7], deadlinePassed: true), .refuse)
    }
}
