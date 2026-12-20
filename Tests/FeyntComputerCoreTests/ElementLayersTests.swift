import CoreGraphics
import XCTest
@testable import FeyntComputerCore

final class ElementLayersTests: XCTestCase {

    // MARK: Layers

    func testLayerRolesAndSubroles() {
        XCTAssertEqual(ElementLayers.layer(role: "AXSheet", subrole: nil), .sheet)
        XCTAssertEqual(ElementLayers.layer(role: "AXPopover", subrole: nil), .popover)
        XCTAssertEqual(ElementLayers.layer(role: "AXMenu", subrole: nil), .menu)
        XCTAssertEqual(ElementLayers.layer(role: "AXWindow", subrole: "AXDialog"), .dialog)
        XCTAssertEqual(ElementLayers.layer(role: "AXWindow", subrole: "AXSystemDialog"), .dialog)
        XCTAssertEqual(ElementLayers.layer(role: "AXGroup", subrole: "AXApplicationDialog"), .dialog, "web dialog")
        XCTAssertEqual(ElementLayers.layer(role: "AXGroup", subrole: "AXApplicationAlertDialog"), .dialog, "web alert")
        XCTAssertNil(ElementLayers.layer(role: "AXWindow", subrole: "AXStandardWindow"))
        XCTAssertNil(ElementLayers.layer(role: "AXWindow", subrole: "AXFloatingWindow"), "an inspector panel is not on top of anything")
        XCTAssertNil(ElementLayers.layer(role: "AXGroup", subrole: nil))
        XCTAssertNil(ElementLayers.layer(role: "AXMenuBar", subrole: nil))
    }

    func testOnlyTheFocusedDialogWindowIsALayer() {
        XCTAssertEqual(ElementLayers.layer(role: "AXWindow", subrole: "AXDialog", isFocusedWindow: true), .dialog,
                       "an alert window is key")
        XCTAssertNil(ElementLayers.layer(role: "AXWindow", subrole: "AXDialog", isFocusedWindow: false),
                     "a Settings panel beside the window in use is not on top of it")
        XCTAssertEqual(ElementLayers.layer(role: "AXSheet", subrole: nil, isFocusedWindow: false), .sheet)
        XCTAssertEqual(ElementLayers.layer(role: "AXGroup", subrole: "AXApplicationDialog", isFocusedWindow: false), .dialog,
                       "a web dialog is inside the page")
        XCTAssertEqual(ElementLayers.layer(role: "AXPopover", subrole: nil, isFocusedWindow: false), .popover)
    }

    // MARK: Dialog text

    func testDialogTextJoinsTitleAndTexts() {
        XCTAssertEqual(ElementLayers.dialogText(title: "Delete 3 items?", texts: ["  This cannot\n be undone. ", "delete 3 items?"]),
                       "Delete 3 items? This cannot be undone.", "whitespace collapsed, the repeated title dropped")
        XCTAssertEqual(ElementLayers.dialogText(title: nil, texts: ["Save changes?"]), "Save changes?")
        XCTAssertNil(ElementLayers.dialogText(title: "  ", texts: ["", "\n"]))
    }

    func testDialogTextIsCapped() {
        let text = ElementLayers.dialogText(title: "Title", texts: [String(repeating: "a", count: 300)])
        XCTAssertEqual(text?.count, ElementLayers.dialogTextLimit)
        XCTAssertTrue(text?.hasSuffix("…") ?? false)
        let many = ElementLayers.dialogText(title: nil, texts: (1...100).map { "Line \($0)." }, limit: 30)
        XCTAssertEqual(many?.count, 30)
        XCTAssertTrue(many?.hasPrefix("Line 1. Line 2.") ?? false)
    }

    // MARK: Selection under the element cap

    private func entry(_ layered: Bool, _ tier: ElementSelection.Tier = .interactive, focused: Bool = false,
                       label: String = "", y: CGFloat) -> ElementSelection.Entry {
        ElementSelection.Entry(layered: layered, focused: focused, tier: tier, label: label,
                               frame: CGRect(x: 0, y: y, width: 40, height: 10))
    }

    func testLayerElementsSurviveTheCap() {
        // A sheet's two buttons and message come first in the entries, then a long page behind it.
        let sheet = [entry(true, label: "Delete", y: 0), entry(true, label: "Cancel", y: 1),
                     entry(true, .text, label: "This cannot be undone", y: 2)]
        let page = (0..<300).map { entry(false, label: "Link \($0)", y: CGFloat(10 + $0)) }
        let result = ElementSelection.choose(sheet + page, budget: 50, layerBudget: 120, maxTexts: 80)
        XCTAssertEqual(Array(result.chosen.prefix(3)), [0, 1, 2], "the sheet's text is kept too")
        XCTAssertEqual(result.chosen.count, 50)
        XCTAssertTrue(result.truncated)
    }

    func testLayerBudgetLeavesRoomForTheRest() {
        let layer = (0..<200).map { entry(true, label: "Popover \($0)", y: CGFloat($0)) }
        var behind = entry(false, focused: true, label: "Focused field", y: 500)
        behind.tier = .interactive
        let result = ElementSelection.choose(layer + [behind], budget: 150, layerBudget: 120, maxTexts: 80)
        XCTAssertEqual(result.chosen.count, 150)
        XCTAssertTrue(result.chosen.contains(200), "the focused element behind still gets in after the layer's share")
        XCTAssertEqual(result.chosen.filter { $0 < 200 }.count, 149, "layer elements past their share compete for the rest")
        XCTAssertTrue(result.truncated)
    }

    func testWithoutLayersThePrioritiesAreUnchanged() {
        let entries = [
            entry(false, .text, label: "Note", y: 0),
            entry(false, .structure, label: "Row", y: 1),
            entry(false, .interactive, label: "Button", y: 2),
            entry(false, .text, focused: true, label: "Focused text", y: 3),
            entry(false, .interactive, label: "Button", y: 2), // duplicate of #2
        ]
        let all = ElementSelection.choose(entries, budget: 10, layerBudget: 120, maxTexts: 80)
        XCTAssertEqual(all.chosen, [0, 1, 2, 3], "listed in their own order, the duplicate once")
        XCTAssertFalse(all.truncated)
        let two = ElementSelection.choose(entries, budget: 2, layerBudget: 120, maxTexts: 80)
        XCTAssertEqual(two.chosen, [2, 3], "focused first, then controls")
        XCTAssertTrue(two.truncated)
        let noTexts = ElementSelection.choose(entries, budget: 10, layerBudget: 120, maxTexts: 0)
        XCTAssertEqual(noTexts.chosen, [1, 2, 3], "the focused text is kept past the text limit")
        XCTAssertTrue(noTexts.truncated)
    }
}
