import CoreGraphics
import XCTest
@testable import FeyntComputerCore

/// `BatchDrop`, `ElementTargetCheck`, `DoneCheck` and the prompt rules that go with them.
final class LoopChecksTests: XCTestCase {

    private func click(_ id: Int) -> Action { .click(.element(id), button: .left, count: 1, modifiers: []) }

    private func screen(app: String = "Mail", count: Int = 20, title: String = "Inbox", truncated: Bool = false,
                        accessibility: Bool = true) -> ScreenObservation {
        let elements = (1...max(1, count)).map {
            UIElementInfo(id: $0, role: "AXButton", label: "Button \($0)", frame: CGRect(x: 0, y: 30 * $0, width: 40, height: 20))
        }
        return ScreenObservation(appName: app, windowTitle: title, canvas: .unknown, elements: count == 0 ? [] : elements,
                                 truncated: truncated, accessibilityAvailable: accessibility)
    }

    // MARK: BatchDrop

    func testAFailureDropsTheRestAndNamesIt() {
        var drop = BatchDrop()
        XCTAssertFalse(drop.isDropping)
        XCTAssertNil(drop.takeNote())
        drop.start(.failed("Click #1"), dropping: [.type("x"), .key([KeyCombo(key: "return")])])
        XCTAssertTrue(drop.isDropping)
        drop.drop(.done) // control commands aren't counted
        drop.drop(.say("Sent!"))
        drop.start(.declined, dropping: []) // the first reason is kept
        let note = drop.takeNote()
        XCTAssertEqual(note, "skipped 3 later command(s) because “Click #1” failed; don't repeat a step that may have worked. Skipped: Type “x”; Press return; Sent!")
        XCTAssertFalse(drop.isDropping, "reading the note ends the dropping")
        XCTAssertNil(drop.takeNote())
    }

    func testTheNoteKeepsWhatMattersWithinTheFeedbackLimit() {
        var drop = BatchDrop()
        let long = String(repeating: "word ", count: 30)
        drop.start(.failed("Click #12"), dropping: (1...6).map { _ in Action.type(long) })
        let note = drop.takeNote() ?? ""
        let shown = ObservationFormatter.format(screen(), feedback: [note])
        XCTAssertTrue(shown.contains("don't repeat a step that may have worked"), "the screen block cuts lines at 200 characters")
    }

    func testGateQuestionsAreNotListedAsSkippedCommands() {
        var drop = BatchDrop()
        drop.start(.failed("Click #1"), dropping: [.confirm("Click “Send” in Mail?"), click(9)])
        XCTAssertEqual(drop.takeNote(), "skipped 1 later command(s) because “Click #1” failed; don't repeat a step that may have worked. Skipped: Click #9")
    }

    func testDeclineNoteAndLongLists() {
        var drop = BatchDrop()
        drop.start(.declined, dropping: [click(1)])
        XCTAssertEqual(drop.takeNote(), "skipped 1 later command(s) after the user declined")
        drop.start(.failed("Open Mail"), dropping: (1...7).map(click))
        XCTAssertTrue(drop.takeNote()?.contains("skipped 7 later command(s)") == true)
        drop.start(.failed("Click #1"), dropping: [])
        XCTAssertNil(drop.takeNote(), "nothing was skipped: the failure itself is in the feedback")
    }

    func testOnlyUIFailuresDropTheRest() {
        XCTAssertTrue(BatchDrop.failureDropsRest(click(1)))
        XCTAssertTrue(BatchDrop.failureDropsRest(.open("Mail")))
        XCTAssertFalse(BatchDrop.failureDropsRest(.annotate(Annotation(kind: .circle, target: .element(3)))))
        XCTAssertFalse(BatchDrop.failureDropsRest(.say("hi")))
        XCTAssertFalse(BatchDrop.failureDropsRest(.wait(milliseconds: 100)))
    }

    // MARK: ElementTargetCheck

    func testMissingIdsAreRefused() {
        let s = screen(count: 5)
        XCTAssertNil(ElementTargetCheck.problem(for: click(3), in: s))
        XCTAssertEqual(ElementTargetCheck.problem(for: click(99), in: s), "no #99 in the latest screen; use only listed ids")
        XCTAssertNil(ElementTargetCheck.problem(for: .click(.point(CGPoint(x: 5, y: 5)), button: .left, count: 1, modifiers: []), in: s))
        XCTAssertNotNil(ElementTargetCheck.problem(for: .drag(from: .element(2), to: .element(42)), in: s))
        XCTAssertNil(ElementTargetCheck.problem(for: .drag(from: .element(2), to: .point(.zero)), in: s))
        XCTAssertNotNil(ElementTargetCheck.problem(for: .scroll(.element(8), dx: 0, dy: 5), in: s))
        XCTAssertNil(ElementTargetCheck.problem(for: .scroll(nil, dx: 0, dy: 5), in: s))
        XCTAssertNotNil(ElementTargetCheck.problem(for: .set(.element(6), "hi"), in: s))
        XCTAssertNotNil(ElementTargetCheck.problem(for: .move(.element(6)), in: s))
        XCTAssertNil(ElementTargetCheck.problem(for: .annotate(Annotation(kind: .circle, target: .element(99))), in: s),
                     "a drawing at a missing id is harmless")
        XCTAssertNil(ElementTargetCheck.problem(for: click(99), in: nil), "no screen yet")
    }

    func testDisabledElementsAreNotRefusedAtParseTime() {
        var s = screen(count: 7)
        s.elements[6].enabled = false // Send stays disabled until the text is typed
        XCTAssertNil(ElementTargetCheck.problem(for: click(7), in: s))
    }

    // MARK: DoneCheck

    func testUnchangedScreenAfterACommitRefusesDone() {
        let after = screen()
        let before = ScreenFingerprint.of(after)
        func refusal(_ action: Action?, before b: Int? = before, after a: ScreenObservation? = nil) -> String? {
            DoneCheck.refusal(lastUIAction: action, before: b, after: a ?? after, openedApp: nil, sparseThreshold: 12)
        }
        XCTAssertEqual(refusal(click(9)), "the screen didn't change after “Click #9”")
        XCTAssertNotNil(refusal(.click(.element(9), button: .right, count: 1, modifiers: [])))
        XCTAssertNotNil(refusal(.key([KeyCombo(key: "return")])))
        XCTAssertNotNil(refusal(.key([KeyCombo(modifiers: [.command], key: "return")])))
        XCTAssertNil(refusal(.click(.point(CGPoint(x: 5, y: 5)), button: .left, count: 1, modifiers: [])), "coordinate clicks: AX can't see pixels")
        XCTAssertNil(refusal(.set(.element(4), "hi")), "a field's value may not show")
        XCTAssertNil(refusal(.type("hi")))
        XCTAssertNil(refusal(.key([KeyCombo(key: "tab")])))
        XCTAssertNil(refusal(click(9), before: nil))
        XCTAssertNil(refusal(click(9), after: screen(title: "Sent")), "the screen changed")
        XCTAssertNil(refusal(click(9), after: screen(truncated: true)))
        let sparse = screen(count: 5)
        XCTAssertNil(DoneCheck.refusal(lastUIAction: click(2), before: ScreenFingerprint.of(sparse), after: sparse,
                                       openedApp: nil, sparseThreshold: 12), "too few elements to tell")
    }

    func testOpenedAppMustBeInFront() {
        func refusal(opened: String, front: String) -> String? {
            DoneCheck.refusal(lastUIAction: .open(opened), before: nil, after: screen(app: front), openedApp: opened, sparseThreshold: 12)
        }
        XCTAssertNil(refusal(opened: "Chrome", front: "Google Chrome"))
        XCTAssertNil(refusal(opened: "mail.app", front: "Mail"))
        XCTAssertNil(refusal(opened: "Mail", front: "Finder"), "Finder in front is accepted")
        XCTAssertEqual(refusal(opened: "Mail", front: "Safari"), "“Mail” is not in front (Safari is)")
        XCTAssertNil(refusal(opened: "https://x.com", front: "Safari"))
        XCTAssertNil(refusal(opened: "~/a.pdf", front: "Preview"))
        XCTAssertNil(refusal(opened: "github.com", front: "Safari"))
        XCTAssertNil(refusal(opened: "/Applications", front: "Finder"))
    }

    func testALocalizedAppNameMatchesByBundleID() {
        func refusal(opened: String, front: String, bundleID: String?) -> String? {
            var after = screen(app: front)
            after.bundleID = bundleID
            return DoneCheck.refusal(lastUIAction: .open(opened), before: nil, after: after, openedApp: opened, sparseThreshold: 12)
        }
        XCTAssertNil(refusal(opened: "Calculator", front: "Rechner", bundleID: "com.apple.calculator"))
        XCTAssertNil(refusal(opened: "Notes", front: "Notizen", bundleID: "com.apple.Notes"))
        XCTAssertNotNil(refusal(opened: "Notes", front: "Safari", bundleID: "com.apple.Safari"))
        XCTAssertNotNil(refusal(opened: "Notes", front: "Rechner", bundleID: nil))
    }

    func testAnOpenedAppMatchesByPid() {
        var after = screen(app: "Nachrichten")
        after.bundleID = "com.apple.MobileSMS"
        after.pid = 42
        func refusal(pid: Int32?) -> String? {
            DoneCheck.refusal(lastUIAction: .open("Messages"), before: nil, after: after, openedApp: "Messages",
                              openedPID: pid, sparseThreshold: 12)
        }
        XCTAssertNil(refusal(pid: 42), "the app the launcher brought forward is in front")
        XCTAssertEqual(refusal(pid: 7), "“Messages” is not in front (Nachrichten is)")
        XCTAssertNotNil(refusal(pid: nil), "without a pid only the name is compared")
    }

    func testReturnInATextAreaIsNotACommit() {
        let area = UIElementInfo(id: 1, role: "AXTextArea", label: "", frame: .zero, focused: true)
        let field = UIElementInfo(id: 1, role: "AXTextField", label: "", frame: .zero, focused: true)
        let returnKey = Action.key([KeyCombo(key: "return")])
        XCTAssertFalse(DoneCheck.needsCheck(lastUIAction: returnKey, openedApp: nil, focused: area), "it types a newline")
        XCTAssertFalse(DoneCheck.needsCheck(lastUIAction: .key([KeyCombo(modifiers: [.shift], key: "return")]), openedApp: nil, focused: area))
        XCTAssertTrue(DoneCheck.needsCheck(lastUIAction: .key([KeyCombo(modifiers: [.command], key: "return")]), openedApp: nil, focused: area))
        XCTAssertTrue(DoneCheck.needsCheck(lastUIAction: returnKey, openedApp: nil, focused: field))
        XCTAssertTrue(DoneCheck.needsCheck(lastUIAction: returnKey, openedApp: nil))
    }

    func testOnlyCommitsAndAppOpensNeedACheck() {
        XCTAssertTrue(DoneCheck.needsCheck(lastUIAction: click(1), openedApp: nil))
        XCTAssertTrue(DoneCheck.needsCheck(lastUIAction: .type("x"), openedApp: "Mail"))
        XCTAssertFalse(DoneCheck.needsCheck(lastUIAction: .type("x"), openedApp: "https://apple.com"))
        XCTAssertFalse(DoneCheck.needsCheck(lastUIAction: .scroll(nil, dx: 0, dy: 5), openedApp: nil))
        XCTAssertFalse(DoneCheck.needsCheck(lastUIAction: nil, openedApp: nil))
    }

    // MARK: Prompt

    func testPromptRules() {
        let prompt = SystemPrompt.base
        XCTAssertTrue(prompt.contains("Use only ids from the latest <screen>; never guess one"))
        XCTAssertTrue(prompt.contains("(disabled)"))
        XCTAssertTrue(prompt.contains("you may still click one right after the command that enables it"),
                      "a Send that turns on once the text is typed can be clicked in the same reply")
        XCTAssertFalse(prompt.contains("can't be used yet"))
        XCTAssertTrue(prompt.contains("If a command fails, the rest of that reply, `done` included, is skipped"))
        XCTAssertTrue(prompt.contains("lines after it are not run"))
        XCTAssertTrue(prompt.contains("follows the user's language"))
        XCTAssertFalse(prompt.contains("after open)"), "open already waits for the app")
    }
}
