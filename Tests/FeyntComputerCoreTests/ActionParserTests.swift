import CoreGraphics
import XCTest
@testable import FeyntComputerCore

final class ActionParserTests: XCTestCase {

    private func action(_ line: String, file: StaticString = #filePath, line l: UInt = #line) -> Action? {
        guard case let .action(a)? = ActionParser.parse(line: line) else {
            XCTFail("expected an action for \(line), got \(String(describing: ActionParser.parse(line: line)))", file: file, line: l)
            return nil
        }
        return a
    }

    private func assertInvalid(_ line: String, contains fragment: String? = nil,
                               file: StaticString = #filePath, line l: UInt = #line) {
        guard case let .invalid(_, reason)? = ActionParser.parse(line: line) else {
            XCTFail("expected invalid for \(line), got \(String(describing: ActionParser.parse(line: line)))", file: file, line: l)
            return
        }
        if let fragment { XCTAssertTrue(reason.contains(fragment), "\(reason)", file: file, line: l) }
    }

    private func click(_ t: Target, _ button: MouseButton = .left, count: Int = 1, mods: [KeyModifier] = []) -> Action {
        .click(t, button: button, count: count, modifiers: mods)
    }

    // MARK: Clicks

    func testClickSynonymsAndTargets() {
        for line in ["click #3", "tap #3", "leftclick #3", "left-click #3", "left_click #3", "CLICK #3", "Click: #3", "click #3."] {
            XCTAssertEqual(action(line), click(.element(3)), line)
        }
        XCTAssertEqual(action("click 640,400"), click(.point(CGPoint(x: 640, y: 400))))
        XCTAssertEqual(action("click @640,400"), click(.point(CGPoint(x: 640, y: 400))))
        XCTAssertEqual(action("click (640, 400)"), click(.point(CGPoint(x: 640, y: 400))))
        XCTAssertEqual(action("click 640, 400"), click(.point(CGPoint(x: 640, y: 400))))
        XCTAssertEqual(action("click [12]"), click(.element(12)))
        XCTAssertEqual(action("click #3 \"Send\""), click(.element(3)))
    }

    func testClickVariantsAndModifiers() {
        XCTAssertEqual(action("double-click #3"), click(.element(3), count: 2))
        XCTAssertEqual(action("doubleclick #3"), click(.element(3), count: 2))
        XCTAssertEqual(action("dblclick #3"), click(.element(3), count: 2))
        XCTAssertEqual(action("click #3 double"), click(.element(3), count: 2))
        XCTAssertEqual(action("click #3 twice"), click(.element(3), count: 2))
        XCTAssertEqual(action("triple-click #3"), click(.element(3), count: 3))
        XCTAssertEqual(action("click #3 triple"), click(.element(3), count: 3))
        XCTAssertEqual(action("right-click #3"), click(.element(3), .right))
        XCTAssertEqual(action("rightclick #3"), click(.element(3), .right))
        XCTAssertEqual(action("click #3 right"), click(.element(3), .right))
        XCTAssertEqual(action("middleclick #3"), click(.element(3), .middle))
        XCTAssertEqual(action("click #3 cmd"), click(.element(3), mods: [.command]))
        XCTAssertEqual(action("click #3 with shift"), click(.element(3), mods: [.shift]))
        XCTAssertEqual(action("click #3 cmd+shift"), click(.element(3), mods: [.command, .shift]))
        XCTAssertEqual(action("click #3 double opt"), click(.element(3), count: 2, mods: [.option]))
    }

    func testClickWithoutTargetIsInvalid() {
        assertInvalid("click", contains: "target")
        assertInvalid("click nowhere", contains: "target")
        assertInvalid("click #-1", contains: "target")
    }

    // MARK: Pointer

    func testMoveAndDrag() {
        XCTAssertEqual(action("move #4"), .move(.element(4)))
        XCTAssertEqual(action("hover 10,20"), .move(.point(CGPoint(x: 10, y: 20))))
        XCTAssertEqual(action("drag #3 #9"), .drag(from: .element(3), to: .element(9)))
        XCTAssertEqual(action("drag #3 to #9"), .drag(from: .element(3), to: .element(9)))
        XCTAssertEqual(action("drag 10,10 -> 20,20"),
                       .drag(from: .point(CGPoint(x: 10, y: 10)), to: .point(CGPoint(x: 20, y: 20))))
        assertInvalid("move", contains: "target")
        assertInvalid("drag #3", contains: "two targets")
    }

    func testScrollForms() {
        XCTAssertEqual(action("scroll down"), .scroll(nil, dx: 0, dy: 5))
        XCTAssertEqual(action("scroll down 10"), .scroll(nil, dx: 0, dy: 10))
        XCTAssertEqual(action("scroll up 3"), .scroll(nil, dx: 0, dy: -3))
        XCTAssertEqual(action("scroll left 2"), .scroll(nil, dx: -2, dy: 0))
        XCTAssertEqual(action("scroll right"), .scroll(nil, dx: 5, dy: 0))
        XCTAssertEqual(action("scroll #5 up 3"), .scroll(.element(5), dx: 0, dy: -3))
        XCTAssertEqual(action("scroll 640,400 down 2"), .scroll(.point(CGPoint(x: 640, y: 400)), dx: 0, dy: 2))
        XCTAssertEqual(action("scroll down by 4 lines"), .scroll(nil, dx: 0, dy: 4))
        XCTAssertEqual(action("scroll down 3 at #5"), .scroll(.element(5), dx: 0, dy: 3))
        XCTAssertEqual(action("scroll 7"), .scroll(nil, dx: 0, dy: 7))
        XCTAssertEqual(action("scroll -4"), .scroll(nil, dx: 0, dy: -4))
        XCTAssertEqual(action("scroll 2 -6"), .scroll(nil, dx: 2, dy: -6))
        XCTAssertEqual(action("scroll up 500"), .scroll(nil, dx: 0, dy: -100))
        XCTAssertEqual(action("swipe down 1"), .scroll(nil, dx: 0, dy: 1))
    }

    // MARK: Text

    func testTypeWithQuotesAndEscapes() {
        XCTAssertEqual(action("type \"hello\""), .type("hello"))
        XCTAssertEqual(action("type \"apple.com\\n\""), .type("apple.com\n"))
        XCTAssertEqual(action("type \"a\\tb\""), .type("a\tb"))
        XCTAssertEqual(action("type \"He said \\\"hi\\\"\""), .type("He said \"hi\""))
        XCTAssertEqual(action("type \"back\\\\slash\""), .type("back\\slash"))
        XCTAssertEqual(action("type “curly quotes”"), .type("curly quotes"))
        XCTAssertEqual(action("type „low quotes“"), .type("low quotes"))
        XCTAssertEqual(action("write \"x\""), .type("x"))
        XCTAssertEqual(action("input \"don't stop\""), .type("don't stop"))
    }

    func testUnterminatedQuoteTypesNothing() {
        // A half-written message must not be typed (a later `key enter` would send it).
        assertInvalid("type \"unterminated rest", contains: "unterminated quote: nothing was typed")
        assertInvalid("type \"Hi Sam,", contains: "use \\n for line breaks")
        assertInvalid("set #7 \"abc", contains: "unterminated quote")
        XCTAssertEqual(ActionParser.parse(line: "type \"Hi\"\n"), .action(.type("Hi")))
        // Messages and questions stay lenient: a cut-off one does no harm.
        XCTAssertEqual(action("say \"hello"), .say("hello"))
        XCTAssertEqual(action("confirm \"Send it?"), .confirm("Send it?"))
        XCTAssertEqual(action("open \"Safari"), .open("Safari"))
        XCTAssertEqual(action("type “Hi”"), .type("Hi"))
    }

    func testCapitalizedSentencesAreProse() {
        XCTAssertEqual(ActionParser.parse(line: "Type the query into search"), .prose("Type the query into search"))
        XCTAssertEqual(ActionParser.parse(line: "Write a haiku."), .prose("Write a haiku."))
        XCTAssertEqual(action("Type \"hello\""), .type("hello"))
        XCTAssertEqual(action("Type hello"), .type("hello"))
        XCTAssertEqual(action("type hello world"), .type("hello world"))
        XCTAssertEqual(action("Open System Settings"), .open("System Settings"))
        XCTAssertEqual(action("Open Safari"), .open("Safari"))
        XCTAssertEqual(ActionParser.parse(line: "Open the settings app"), .prose("Open the settings app"))
        XCTAssertEqual(ActionParser.parse(line: "Go to the Downloads folder."), .prose("Go to the Downloads folder."))
        XCTAssertEqual(action("open the settings"), .open("the settings"), "lowercase is still a command")
    }

    func testTypeUnquotedRestOfLine() {
        XCTAssertEqual(action("type hello world"), .type("hello world"))
        XCTAssertEqual(action("type   spaced   out  "), .type("spaced   out"))
        XCTAssertEqual(action("type apple.com\\n"), .type("apple.com\n"))
        XCTAssertEqual(action("type 'single quoted'"), .type("single quoted"))
        XCTAssertEqual(action("type `npm test`"), .type("npm test"))
        XCTAssertEqual(action("type it's fine"), .type("it's fine"))
        XCTAssertEqual(action("type C:\\path"), .type("C:\\path"))
        assertInvalid("type", contains: "needs text")
    }

    func testSet() {
        XCTAssertEqual(action("set #7 \"hello\""), .set(.element(7), "hello"))
        XCTAssertEqual(action("set #7 to \"hello\""), .set(.element(7), "hello"))
        XCTAssertEqual(action("set #7 = hello world"), .set(.element(7), "hello world"))
        XCTAssertEqual(action("fill #2 \"a\""), .set(.element(2), "a"))
        XCTAssertEqual(action("set #7"), .set(.element(7), ""))
        assertInvalid("set \"hello\"", contains: "target")
    }

    // MARK: Keys

    func testKeyCombos() {
        XCTAssertEqual(action("key cmd+shift+t"), .key([KeyCombo(modifiers: [.command, .shift], key: "t")]))
        XCTAssertEqual(action("key Cmd+Shift+T"), .key([KeyCombo(modifiers: [.command, .shift], key: "t")]))
        XCTAssertEqual(action("key tab*3"), .key([KeyCombo(key: "tab", repeatCount: 3)]))
        XCTAssertEqual(action("key cmd++"), .key([KeyCombo(modifiers: [.command, .shift], key: "=")]))
        XCTAssertEqual(action("key cmd+?"), .key([KeyCombo(modifiers: [.command, .shift], key: "/")]))
        XCTAssertEqual(action("key cmd+,"), .key([KeyCombo(modifiers: [.command], key: ",")]))
        XCTAssertEqual(action("key A"), .key([KeyCombo(modifiers: [.shift], key: "a")]))
        XCTAssertEqual(action("key cmd+A"), .key([KeyCombo(modifiers: [.command], key: "a")]))
        XCTAssertEqual(action("key enter"), .key([KeyCombo(key: "return")]))
        XCTAssertEqual(action("press esc"), .key([KeyCombo(key: "escape")]))
        XCTAssertEqual(action("key cmd+l, enter"), .key([KeyCombo(modifiers: [.command], key: "l"), KeyCombo(key: "return")]))
        XCTAssertEqual(action("key tab then tab and enter"),
                       .key([KeyCombo(key: "tab"), KeyCombo(key: "tab"), KeyCombo(key: "return")]))
        XCTAssertEqual(action("key \"cmd+s\""), .key([KeyCombo(modifiers: [.command], key: "s")]))
        XCTAssertEqual(action("hotkey ctrl+alt+f5"), .key([KeyCombo(modifiers: [.control, .option], key: "f5")]))
        XCTAssertEqual(action("key down*10"), .key([KeyCombo(key: "down", repeatCount: 10)]))
    }

    func testUnknownKeysAreInvalid() {
        assertInvalid("key blah", contains: "unknown key")
        assertInvalid("key cmd+shift", contains: "unknown key")
        assertInvalid("key hyper+t", contains: "unknown key")
        assertInvalid("key", contains: "at least one key")
    }

    // MARK: Apps, timing, control

    func testOpen() {
        XCTAssertEqual(action("open \"Safari\""), .open("Safari"))
        XCTAssertEqual(action("open Safari"), .open("Safari"))
        XCTAssertEqual(action("open https://apple.com/mac"), .open("https://apple.com/mac"))
        XCTAssertEqual(action("launch app Notes"), .open("Notes"))
        XCTAssertEqual(action("go to apple.com"), .open("apple.com"))
        assertInvalid("open", contains: "app name")
    }

    func testWait() {
        XCTAssertEqual(action("wait 500"), .wait(milliseconds: 500))
        XCTAssertEqual(action("wait 300ms"), .wait(milliseconds: 300))
        XCTAssertEqual(action("wait 2s"), .wait(milliseconds: 2000))
        XCTAssertEqual(action("wait 1.5 s"), .wait(milliseconds: 1500))
        XCTAssertEqual(action("wait"), .wait(milliseconds: 500))
        XCTAssertEqual(action("sleep 60s"), .wait(milliseconds: 15_000))
    }

    func testLookSayConfirmDone() {
        XCTAssertEqual(action("look"), .look(screenshot: false))
        XCTAssertEqual(action("look screenshot"), .look(screenshot: true))
        XCTAssertEqual(action("screenshot"), .look(screenshot: true))
        XCTAssertEqual(action("say \"Hi there\""), .say("Hi there"))
        XCTAssertEqual(action("say hello there"), .say("hello there"))
        XCTAssertNil(ActionParser.parse(line: "say"))
        XCTAssertEqual(action("confirm \"Send the email?\""), .confirm("Send the email?"))
        XCTAssertEqual(action("confirm"), .confirm("Continue?"))
        for line in ["done", "Done.", "DONE!", "finish", "completed"] {
            XCTAssertEqual(action(line), .done, line)
        }
        XCTAssertEqual(action("clear"), .clearAnnotations)
    }

    // MARK: Annotations

    func testCircleArrowBoxHighlight() {
        XCTAssertEqual(action("circle #4 \"here\" red"),
                       .annotate(Annotation(kind: .circle, target: .element(4), label: "here", color: "red")))
        XCTAssertEqual(action("arrow #4 \"Click\""),
                       .annotate(Annotation(kind: .arrow, target: .element(4), label: "Click")))
        XCTAssertEqual(action("point-to 100,200"),
                       .annotate(Annotation(kind: .arrow, target: .point(CGPoint(x: 100, y: 200)))))
        XCTAssertEqual(action("highlight #3 #FF8800"),
                       .annotate(Annotation(kind: .highlight, target: .element(3), color: "#ff8800")))
        XCTAssertEqual(action("circle #2 in blue labeled Save"),
                       .annotate(Annotation(kind: .circle, target: .element(2), label: "Save", color: "blue")))
        assertInvalid("circle", contains: "target")
    }

    func testRectLiterals() {
        let rect = CGRect(x: 10, y: 20, width: 300, height: 200)
        XCTAssertEqual(action("box 10,20,300,200"), .annotate(Annotation(kind: .box, rect: rect)))
        XCTAssertEqual(action("box 10, 20, 300, 200 \"Area\""), .annotate(Annotation(kind: .box, rect: rect, label: "Area")))
        XCTAssertEqual(action("box (10,20,300,200) green"), .annotate(Annotation(kind: .box, rect: rect, color: "green")))
        XCTAssertEqual(action("highlight 10,20,300,200"), .annotate(Annotation(kind: .highlight, rect: rect)))
        XCTAssertEqual(action("box #3"), .annotate(Annotation(kind: .box, target: .element(3))))
        // Two numbers are a point, not a rectangle.
        XCTAssertEqual(action("circle 100,100"), .annotate(Annotation(kind: .circle, target: .point(CGPoint(x: 100, y: 100)))))
    }

    func testNotes() {
        XCTAssertEqual(action("note \"Click here\" #12"),
                       .annotate(Annotation(kind: .note, target: .element(12), label: "Click here")))
        XCTAssertEqual(action("note #12 \"Click here\""),
                       .annotate(Annotation(kind: .note, target: .element(12), label: "Click here")))
        XCTAssertEqual(action("note 640,400 \"Text\" blue"),
                       .annotate(Annotation(kind: .note, target: .point(CGPoint(x: 640, y: 400)), label: "Text", color: "blue")))
        XCTAssertEqual(action("note \"Free floating\""), .annotate(Annotation(kind: .note, label: "Free floating")))
        XCTAssertEqual(action("note #3 loose words here"),
                       .annotate(Annotation(kind: .note, target: .element(3), label: "loose words here")))
        assertInvalid("note", contains: "needs text")
    }

    func testDraw() {
        let pts = [CGPoint(x: 100, y: 100), CGPoint(x: 200, y: 150), CGPoint(x: 300, y: 100)]
        XCTAssertEqual(action("draw 100,100 200,150 300,100"), .annotate(Annotation(kind: .path, points: pts)))
        XCTAssertEqual(action("draw 100,100 -> 200,150 -> 300,100 red"),
                       .annotate(Annotation(kind: .path, points: pts, color: "red")))
        assertInvalid("draw 100,100", contains: "two points")
    }

    // MARK: Leniency

    func testListMarkersBackticksAndFences() {
        for line in ["- click #3", "* click #3", "• click #3", "1. click #3", "12) click #3", "`click #3`", "  - `click #3`"] {
            XCTAssertEqual(action(line), click(.element(3)), line)
        }
        for line in ["```", "```text", "", "   ", "// comment", "#", "# Heading"] {
            XCTAssertNil(ActionParser.parse(line: line), line)
        }
    }

    func testProseFallbackAndInvalidLines() {
        XCTAssertEqual(ActionParser.parse(line: "Sure! Opening Safari now."), .prose("Sure! Opening Safari now."))
        XCTAssertEqual(ActionParser.parse(line: "Okay."), .prose("Okay."))
        assertInvalid("frobnicate", contains: "unknown command")
        assertInvalid("#12", contains: "unknown command")
        assertInvalid("42", contains: "unknown command")
    }

    // MARK: Streaming

    func testStreamingCharacterByCharacter() {
        let reply = "click #3\ntype \"hi\\n\"\nkey cmd+s\nlook\ndone"
        var parser = StreamingActionParser()
        var results: [ParseResult] = []
        for ch in reply { results += parser.feed(String(ch)) }
        XCTAssertEqual(results.count, 4, "the last line has no newline yet")
        XCTAssertEqual(parser.pending, "done")
        results += parser.finish()
        XCTAssertEqual(results, [
            .action(click(.element(3))),
            .action(.type("hi\n")),
            .action(.key([KeyCombo(modifiers: [.command], key: "s")])),
            .action(.look(screenshot: false)),
            .action(.done),
        ])
        XCTAssertEqual(parser.pending, "")
        XCTAssertEqual(parser.finish(), [])
    }

    func testStreamingArbitraryChunks() {
        let reply = "- click #1\n```\nscroll down 3\r\nsay \"Done with that\"\n\ndone\n"
        let expected: [ParseResult] = [
            .action(click(.element(1))),
            .action(.scroll(nil, dx: 0, dy: 3)),
            .action(.say("Done with that")),
            .action(.done),
        ]
        let chars = Array(reply)
        for chunkSize in [1, 2, 3, 5, 7, 11, 64] {
            var parser = StreamingActionParser()
            var results: [ParseResult] = []
            var i = 0
            while i < chars.count {
                let end = min(i + chunkSize, chars.count)
                results += parser.feed(String(chars[i..<end]))
                i = end
            }
            results += parser.finish()
            XCTAssertEqual(results, expected, "chunk size \(chunkSize)")
        }
    }

    func testStreamingCRLFSplitAcrossDeltas() {
        var parser = StreamingActionParser()
        XCTAssertEqual(parser.feed("click #1\r"), [.action(click(.element(1)))])
        XCTAssertEqual(parser.feed("\nclick #2\r\n"), [.action(click(.element(2)))])
        XCTAssertEqual(parser.finish(), [])
    }

    func testStreamingResetDropsPartialLine() {
        var parser = StreamingActionParser()
        XCTAssertEqual(parser.feed("click #"), [])
        parser.reset()
        XCTAssertEqual(parser.feed("done\n"), [.action(.done)])
    }
}
