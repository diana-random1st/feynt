import CoreGraphics
import XCTest
@testable import FeyntComputerCore

final class KeyCodesTests: XCTestCase {

    func testCanonicalKeysAndAliases() {
        XCTAssertEqual(KeyCodes.canonicalKey("enter"), "return")
        XCTAssertEqual(KeyCodes.canonicalKey("Return"), "return")
        XCTAssertEqual(KeyCodes.canonicalKey("esc"), "escape")
        XCTAssertEqual(KeyCodes.canonicalKey("backspace"), "delete")
        XCTAssertEqual(KeyCodes.canonicalKey("del"), "forwarddelete")
        XCTAssertEqual(KeyCodes.canonicalKey("pgdn"), "pagedown")
        XCTAssertEqual(KeyCodes.canonicalKey("plus"), "=")
        XCTAssertEqual(KeyCodes.canonicalKey("F12"), "f12")
        XCTAssertNil(KeyCodes.canonicalKey("hyper"))
    }

    func testKeyCodes() {
        XCTAssertEqual(KeyCodes.keyCode(for: "a"), 0)
        XCTAssertEqual(KeyCodes.keyCode(for: "return"), 36)
        XCTAssertEqual(KeyCodes.keyCode(for: "tab"), 48)
        XCTAssertEqual(KeyCodes.keyCode(for: "space"), 49)
        XCTAssertEqual(KeyCodes.keyCode(for: "escape"), 53)
        XCTAssertEqual(KeyCodes.keyCode(for: "left"), 123)
        XCTAssertEqual(KeyCodes.keyCode(for: "f1"), 122)
        XCTAssertEqual(KeyCodes.keyCode(for: "f20"), 90)
        XCTAssertNil(KeyCodes.keyCode(for: "nope"))
    }

    func testModifiersAndFlags() {
        XCTAssertEqual(KeyCodes.modifier(named: "Cmd"), .command)
        XCTAssertEqual(KeyCodes.modifier(named: "⌘"), .command)
        XCTAssertEqual(KeyCodes.modifier(named: "alt"), .option)
        XCTAssertEqual(KeyCodes.modifier(named: "ctl"), .control)
        XCTAssertEqual(KeyCodes.modifier(named: "fn"), .function)
        XCTAssertNil(KeyCodes.modifier(named: "a"))
        let flags = KeyCodes.flags(for: [.command, .shift, .option, .control, .function])
        XCTAssertTrue(flags.contains(.maskCommand))
        XCTAssertTrue(flags.contains(.maskShift))
        XCTAssertTrue(flags.contains(.maskAlternate))
        XCTAssertTrue(flags.contains(.maskControl))
        XCTAssertTrue(flags.contains(.maskSecondaryFn))
        XCTAssertEqual(KeyCodes.flags(for: []), CGEventFlags())
    }

    func testParseCombo() {
        XCTAssertEqual(KeyCodes.parseCombo("cmd+shift+t"), KeyCombo(modifiers: [.command, .shift], key: "t"))
        XCTAssertEqual(KeyCodes.parseCombo("cmd+cmd+t"), KeyCombo(modifiers: [.command], key: "t"))
        XCTAssertEqual(KeyCodes.parseCombo("tab*3"), KeyCombo(key: "tab", repeatCount: 3))
        XCTAssertEqual(KeyCodes.parseCombo("down*500"), KeyCombo(key: "down", repeatCount: 100))
        XCTAssertEqual(KeyCodes.parseCombo("cmd++"), KeyCombo(modifiers: [.command, .shift], key: "="))
        XCTAssertEqual(KeyCodes.parseCombo("+"), KeyCombo(modifiers: [.shift], key: "="))
        XCTAssertEqual(KeyCodes.parseCombo("cmd+?"), KeyCombo(modifiers: [.command, .shift], key: "/"))
        XCTAssertEqual(KeyCodes.parseCombo("*"), KeyCombo(modifiers: [.shift], key: "8"))
        XCTAssertEqual(KeyCodes.parseCombo("ctrl+alt+delete"), KeyCombo(modifiers: [.control, .option], key: "delete"))
        XCTAssertEqual(KeyCodes.parseCombo("Z"), KeyCombo(modifiers: [.shift], key: "z"))
        XCTAssertEqual(KeyCodes.parseCombo("ctrl+C"), KeyCombo(modifiers: [.control], key: "c"))
        XCTAssertEqual(KeyCodes.parseCombo("shift+A"), KeyCombo(modifiers: [.shift], key: "a"))
        XCTAssertNil(KeyCodes.parseCombo(""))
        XCTAssertNil(KeyCodes.parseCombo("shift"))
        XCTAssertNil(KeyCodes.parseCombo("cmd+bogus"))
        XCTAssertNil(KeyCodes.parseCombo("tab*0"))
        XCTAssertNil(KeyCodes.parseCombo("é"))
    }

    func testDisplayName() {
        XCTAssertEqual(KeyCombo(modifiers: [.command, .shift], key: "t").displayName, "⌘⇧t")
        XCTAssertEqual(KeyCombo(key: "tab", repeatCount: 3).displayName, "tab×3")
    }
}

final class CanvasTests: XCTestCase {

    func testFittingScalesDownAndKeepsAspect() {
        let canvas = Canvas.fitting(display: CGRect(x: 0, y: 0, width: 1440, height: 900), maxWidth: 1280)
        XCTAssertEqual(canvas.size, CGSize(width: 1280, height: 800))
        XCTAssertEqual(canvas.scale, 1280.0 / 1440.0, accuracy: 1e-9)
    }

    func testFittingNeverUpscales() {
        let canvas = Canvas.fitting(display: CGRect(x: 0, y: 0, width: 1024, height: 768), maxWidth: 1568)
        XCTAssertEqual(canvas.size, CGSize(width: 1024, height: 768))
        XCTAssertEqual(canvas.scale, 1, accuracy: 1e-9)
    }

    func testRoundTripOnSecondaryDisplay() {
        // A display to the right of and above the primary one (negative y in Quartz space).
        let canvas = Canvas.fitting(display: CGRect(x: 1440, y: -300, width: 2560, height: 1440), maxWidth: 1280)
        XCTAssertEqual(canvas.size, CGSize(width: 1280, height: 720))
        let screen = CGPoint(x: 2000, y: 100)
        let c = canvas.toCanvas(screen)
        XCTAssertEqual(c.x, 280, accuracy: 1e-9)
        XCTAssertEqual(c.y, 200, accuracy: 1e-9)
        let back = canvas.toScreen(c)
        XCTAssertEqual(back.x, screen.x, accuracy: 1e-9)
        XCTAssertEqual(back.y, screen.y, accuracy: 1e-9)

        let rect = CGRect(x: 1540, y: -200, width: 200, height: 100)
        let cr = canvas.toCanvas(rect)
        XCTAssertEqual(cr, CGRect(x: 50, y: 50, width: 100, height: 50))
        let rb = canvas.toScreen(cr)
        XCTAssertEqual(rb.origin.x, rect.origin.x, accuracy: 1e-9)
        XCTAssertEqual(rb.origin.y, rect.origin.y, accuracy: 1e-9)
        XCTAssertEqual(rb.width, rect.width, accuracy: 1e-9)
        XCTAssertEqual(rb.height, rect.height, accuracy: 1e-9)
    }

    func testContainsWithTolerance() {
        let canvas = Canvas(displayFrame: CGRect(x: 0, y: 0, width: 1280, height: 800), size: CGSize(width: 1280, height: 800))
        XCTAssertTrue(canvas.contains(canvasPoint: CGPoint(x: 0, y: 0)))
        XCTAssertTrue(canvas.contains(canvasPoint: CGPoint(x: 1280.5, y: 800.5)))
        XCTAssertFalse(canvas.contains(canvasPoint: CGPoint(x: -5, y: 10)))
        XCTAssertFalse(canvas.contains(canvasPoint: CGPoint(x: 10, y: 900)))
    }

    func testDegenerateDisplay() {
        let canvas = Canvas.fitting(display: .zero, maxWidth: 1280)
        XCTAssertEqual(canvas.size, CGSize(width: 1, height: 1))
        XCTAssertEqual(canvas.scale, 1)
    }
}
