import XCTest
@testable import FeyntComputerCore

final class SetFocusCheckTests: XCTestCase {

    // MARK: - preflight

    func testNonTextControlsAreRefusedBeforeAnythingMoves() {
        XCTAssertEqual(SetFocusCheck.preflight(targetRole: "AXButton", id: 12),
                       "#12 is a button, not a text field; nothing was typed")
        XCTAssertEqual(SetFocusCheck.preflight(targetRole: "AXLink", id: 3),
                       "#3 is a link, not a text field; nothing was typed")
        XCTAssertEqual(SetFocusCheck.preflight(targetRole: "AXStaticText", id: 4),
                       "#4 is a label, not a text field; nothing was typed")
        XCTAssertEqual(SetFocusCheck.preflight(targetRole: "AXImage", id: 5),
                       "#5 is an image, not a text field; nothing was typed")
        XCTAssertNotNil(SetFocusCheck.preflight(targetRole: "AXCheckBox", id: 1))
        XCTAssertNotNil(SetFocusCheck.preflight(targetRole: "AXMenuItem", id: 1))
    }

    func testTextAndUncertainTargetsPassThePreflight() {
        for role in ["AXTextField", "AXTextArea", "AXComboBox", "AXSearchField", "AXSecureTextField",
                     "AXDateField", "AXTimeField", "AXCell", "AXGroup", "AXSomethingNew", ""] {
            XCTAssertNil(SetFocusCheck.preflight(targetRole: role, id: 1), role)
        }
        XCTAssertNil(SetFocusCheck.preflight(targetRole: nil, id: 1))
    }

    // MARK: - decide, element targets

    private func element(_ relation: SetFocusCheck.FocusRelation, role: String? = "AXTextField",
                         deadline: Bool = false) -> SetFocusCheck.Decision {
        SetFocusCheck.decide(targetIsElement: true, focusedRole: role, relation: relation,
                             deadlinePassed: deadline, targetName: "#12")
    }

    func testElementTargetProceedsWhenFocusIsTheTargetOrInsideIt() {
        XCTAssertEqual(element(.same), .proceed)
        XCTAssertEqual(element(.inside), .proceed)
        XCTAssertEqual(element(.inside, role: nil), .proceed)
        XCTAssertEqual(element(.same, deadline: true), .proceed)
    }

    func testElementTargetProceedsWhenAComboBoxAroundItHasFocus() {
        XCTAssertEqual(element(.around, role: "AXComboBox"), .proceed)
        XCTAssertEqual(element(.around, role: "AXTextField"), .proceed)
        XCTAssertEqual(element(.around, role: "AXTextArea"), .proceed)
    }

    func testFocusOnADialogAroundTheFieldWaitsThenRefuses() {
        // A web dialog focuses its own container; the field inside didn't take the focus yet.
        XCTAssertEqual(element(.around, role: "AXGroup"), .wait)
        XCTAssertEqual(element(.around, role: nil), .wait)
        guard case .refuse(let message) = element(.around, role: "AXGroup", deadline: true) else {
            return XCTFail("expected a refusal")
        }
        XCTAssertTrue(message.contains("nothing was typed"), message)
    }

    func testControlInsideTheTargetIsNotAField() {
        // The model aimed at a search box wrapper; the click focused the clear button inside it.
        XCTAssertEqual(element(.inside, role: "AXButton"), .wait)
        XCTAssertEqual(element(.inside, role: "AXLink"), .wait)
    }

    func testElementTargetWaitsWhenFocusIsElsewhereThenRefuses() {
        XCTAssertEqual(element(.different, role: "AXTextArea"), .wait)
        guard case .refuse(let message) = element(.different, role: "AXTextArea", deadline: true) else {
            return XCTFail("expected a refusal")
        }
        XCTAssertEqual(message, "#12 did not take keyboard focus (focus is in a textarea); nothing was typed. "
                       + "Look again, or click it and use type")
    }

    func testElementTargetProceedsWhenFocusCannotBeRead() {
        XCTAssertEqual(element(.unknown, role: nil), .proceed)
        XCTAssertEqual(element(.unknown, role: nil, deadline: true), .proceed)
    }

    func testFocusOnThePageAroundAWebFieldIsNotEnough() {
        XCTAssertEqual(element(.around, role: "AXWebArea"), .wait)
        XCTAssertEqual(element(.around, role: "AXScrollArea"), .wait)
        XCTAssertEqual(element(.inside, role: "AXWebArea"), .wait)
        guard case .refuse(let message) = element(.around, role: "AXWebArea", deadline: true) else {
            return XCTFail("expected a refusal")
        }
        XCTAssertTrue(message.contains("focus is in a webpage"))
    }

    func testUnknownFocusedRoleIsDescribedGenerically() {
        guard case .refuse(let message) = element(.different, role: nil, deadline: true) else {
            return XCTFail("expected a refusal")
        }
        XCTAssertTrue(message.contains("focus is in another element"))
        XCTAssertTrue(message.contains("nothing was typed"))
    }

    // MARK: - decide, point targets

    private func point(role: String?, deadline: Bool = false) -> SetFocusCheck.Decision {
        SetFocusCheck.decide(targetIsElement: false, focusedRole: role, relation: .unknown,
                             deadlinePassed: deadline, targetName: "640,412")
    }

    func testPointTargetProceedsInTextLikeFocus() {
        for role: String? in ["AXTextArea", "AXTextField", "AXComboBox", "AXGroup", "AXCell", nil] {
            XCTAssertEqual(point(role: role), .proceed, role ?? "nil")
        }
    }

    func testPointTargetRefusesPagesListsAndControlsAtTheDeadline() {
        for role in ["AXWebArea", "AXList", "AXOutline", "AXTable", "AXBrowser", "AXScrollArea", "AXButton"] {
            XCTAssertEqual(point(role: role), .wait, role)
            guard case .refuse(let message) = point(role: role, deadline: true) else {
                XCTFail("expected a refusal for \(role)")
                continue
            }
            XCTAssertTrue(message.hasPrefix("640,412 did not take keyboard focus"), message)
            XCTAssertTrue(message.contains("nothing was typed"), message)
        }
    }

    // MARK: - focusLanded (the AX-focus fast path)

    func testFastPathNeedsAPositiveReading() {
        XCTAssertTrue(SetFocusCheck.focusLanded(focusedRole: "AXTextField", relation: .same))
        XCTAssertTrue(SetFocusCheck.focusLanded(focusedRole: "AXTextField", relation: .inside))
        XCTAssertTrue(SetFocusCheck.focusLanded(focusedRole: "AXComboBox", relation: .around))
        XCTAssertFalse(SetFocusCheck.focusLanded(focusedRole: "AXWebArea", relation: .inside))
        // An AX focus request that the app (Chrome) applies later reads back the old focus: a
        // dialog around the field must not count as the field.
        XCTAssertFalse(SetFocusCheck.focusLanded(focusedRole: "AXGroup", relation: .around))
        XCTAssertFalse(SetFocusCheck.focusLanded(focusedRole: "AXButton", relation: .inside))
        XCTAssertFalse(SetFocusCheck.focusLanded(focusedRole: nil, relation: .unknown))
        XCTAssertFalse(SetFocusCheck.focusLanded(focusedRole: "AXTextArea", relation: .different))
    }

    // MARK: - AddressBarCheck

    func testOmniboxOutsideThePageIsAccepted() {
        XCTAssertTrue(AddressBarCheck.accepts(role: "AXTextField", inWebArea: false, pidMatches: true))
        XCTAssertTrue(AddressBarCheck.accepts(role: "AXComboBox", inWebArea: false, pidMatches: true))
    }

    func testAnythingElseFallsBackToANewTab() {
        XCTAssertFalse(AddressBarCheck.accepts(role: "AXTextField", inWebArea: true, pidMatches: true), "inside a page")
        XCTAssertFalse(AddressBarCheck.accepts(role: "AXTextField", inWebArea: false, pidMatches: false), "wrong app")
        XCTAssertFalse(AddressBarCheck.accepts(role: "AXWebArea", inWebArea: false, pidMatches: true), "the page")
        XCTAssertFalse(AddressBarCheck.accepts(role: nil, inWebArea: false, pidMatches: true), "no reading")
        XCTAssertFalse(AddressBarCheck.accepts(role: "AXTextField", inWebArea: nil, pidMatches: true), "hop cap reached")
    }
}
