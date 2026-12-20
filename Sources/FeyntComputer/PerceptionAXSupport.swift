import ApplicationServices
import CoreGraphics
import Foundation

/// The attributes of one AX element, decoded from a single batched read.
struct PerceptionAXNode {
    var role: String
    var subrole: String?
    var title: String?
    /// `AXDescription`.
    var detail: String?
    var placeholder: String?
    var help: String?
    /// Text form of `AXValue` (strings and numbers only, capped). Always nil for secure fields.
    var value: String?
    /// Quartz global points; nil when position or size is missing or nonsensical.
    var frame: CGRect?
    var enabled: Bool
    var focused: Bool
    var selected: Bool
    var children: [AXUIElement]
    /// Read with the light batch (`PerceptionAX.lightNodeAttributeNames`): `value` and `children`
    /// were not fetched; read them with `PerceptionAX.readValue` / `copyElements(_:attribute:maxCount:)`.
    var isPartial = false
    /// `AXNumberOfCharacters`, read by the light batch only (nil when unsupported).
    var characterCount: Int?
    /// The full length of a text value (UTF-16 units) before `value` was capped, so an edit past the cap
    /// (output appended to a terminal, typing at the end of a long document) still changes the screen.
    var valueLength: Int?

    /// The frame, if it has a clickable area.
    var usableFrame: CGRect? {
        guard let frame, frame.width >= 1, frame.height >= 1 else { return nil }
        return frame
    }
}

/// Attribute names, role tables, value decoding and text cleanup for the Accessibility API.
/// Stateless and safe to call from any thread.
enum PerceptionAX {

    // MARK: - Attribute batches

    /// Read for every visited node in one IPC round trip. Order must match `NodeSlot`.
    static let nodeAttributeNames = [
        "AXRole", "AXSubrole", "AXTitle", "AXDescription", "AXValue", "AXPlaceholderValue", "AXHelp",
        "AXPosition", "AXSize", "AXEnabled", "AXFocused", "AXSelected", "AXChildren",
    ]

    enum NodeSlot: Int {
        case role, subrole, title, detail, value, placeholder, help, position, size, enabled, focused, selected, children
    }

    /// For elements that may hold a whole document (a terminal's scrollback, an editor's text area)
    /// or thousands of rows (big tables and outlines): the node batch without `AXValue` and
    /// `AXChildren`, which the caller then reads with a size limit. `AXNumberOfCharacters` takes the
    /// value's slot and there is no children slot; otherwise the order matches `NodeSlot`.
    static let lightNodeAttributeNames = [
        "AXRole", "AXSubrole", "AXTitle", "AXDescription", "AXNumberOfCharacters", "AXPlaceholderValue", "AXHelp",
        "AXPosition", "AXSize", "AXEnabled", "AXFocused", "AXSelected",
    ]

    /// Values are shown capped at this many UTF-16 units.
    static let valueLimit = 200
    /// Longer text values are read by range (`AXStringForRange`) instead of whole.
    private static let wholeValueMaxCharacters = 2_000
    /// Without range support, a value up to this long is still copied whole; a longer one is skipped.
    private static let unrangedValueMaxCharacters = 50_000

    /// A cheaper batch used to find a label for an unlabeled button or link among its children.
    static let labelAttributeNames = ["AXRole", "AXTitle", "AXDescription", "AXValue", "AXChildren"]

    enum LabelSlot: Int {
        case role, title, detail, value, children
    }

    /// Read per parent while looking for the sheet or web dialog around the focused element.
    static let ancestorAttributeNames = ["AXRole", "AXSubrole", "AXParent"]

    enum AncestorSlot: Int {
        case role, subrole, parent
    }

    /// Read once per observation on the application element.
    static let appAttributeNames = [
        "AXFocusedWindow", "AXMainWindow", "AXWindows", "AXMenuBar", "AXFocusedUIElement", "AXChildren",
    ]

    enum AppSlot: Int {
        case focusedWindow, mainWindow, windows, menuBar, focusedElement, children
    }

    // MARK: - Role tables

    /// Controls the model can act on.
    static let interactiveRoles: Set<String> = [
        "AXButton", "AXTextField", "AXTextArea", "AXSecureTextField", "AXSearchField", "AXCheckBox",
        "AXRadioButton", "AXPopUpButton", "AXComboBox", "AXMenuButton", "AXLink", "AXMenuItem",
        "AXMenuBarItem", "AXSlider", "AXIncrementor", "AXStepper", "AXDisclosureTriangle", "AXTab",
        "AXColorWell", "AXDateField", "AXTimeField", "AXSwitch", "AXToggle",
    ]

    static let interactiveSubroles: Set<String> = [
        "AXTabButton", "AXSearchField", "AXSecureTextField", "AXSwitch", "AXToggle",
    ]

    /// Roles whose `AXValue` is worth showing.
    static let valueRoles: Set<String> = [
        "AXTextField", "AXTextArea", "AXSearchField", "AXComboBox", "AXDateField", "AXTimeField",
        "AXCheckBox", "AXRadioButton", "AXSwitch", "AXToggle", "AXSlider", "AXIncrementor", "AXStepper",
        "AXPopUpButton",
    ]

    /// Unlabeled controls of these roles borrow the text of their first child text or image.
    static let childLabelRoles: Set<String> = [
        "AXButton", "AXLink", "AXMenuButton", "AXCheckBox", "AXRadioButton", "AXDisclosureTriangle", "AXTab",
    ]

    /// Roles whose subtree is never worth walking (their children duplicate them or are decoration).
    static let leafRoles: Set<String> = [
        "AXButton", "AXLink", "AXCheckBox", "AXRadioButton", "AXTextField", "AXSecureTextField",
        "AXTextArea", "AXSearchField", "AXSlider", "AXIncrementor", "AXStepper", "AXColorWell",
        "AXDateField", "AXTimeField", "AXSwitch", "AXToggle", "AXDisclosureTriangle", "AXTab",
        "AXStaticText", "AXImage", "AXScrollBar", "AXValueIndicator", "AXSplitter", "AXGrowArea",
        "AXBusyIndicator", "AXProgressIndicator", "AXLevelIndicator", "AXRelevanceIndicator",
        "AXRuler", "AXRulerMarker", "AXHandle", "AXMatte",
        // A table column's children are the same cells its rows already expose.
        "AXColumn",
    ]

    /// Elements drawn above their parent (their own frame is their clip, not the parent's).
    static let floatingRoles: Set<String> = ["AXWindow", "AXSheet", "AXMenu", "AXPopover", "AXDrawer"]

    /// Viewports: children outside them are scrolled out of view.
    static let clippingRoles: Set<String> = ["AXScrollArea", "AXWebArea"]

    /// Secondary windows worth reading besides the focused one.
    static func isAuxiliaryWindow(role: String, subrole: String?) -> Bool {
        if role == "AXSheet" || role == "AXPopover" || role == "AXDrawer" { return true }
        guard let subrole else { return false }
        return subrole == "AXDialog" || subrole == "AXSystemDialog"
            || subrole == "AXFloatingWindow" || subrole == "AXSystemFloatingWindow"
    }

    static func isInteractive(role: String, subrole: String?) -> Bool {
        interactiveRoles.contains(role) || subrole.map(interactiveSubroles.contains) == true
    }

    /// Password fields: their value is never read or shown.
    static func isSecure(role: String, subrole: String?) -> Bool {
        role == "AXSecureTextField" || subrole == "AXSecureTextField"
    }

    /// For big tables and lists, an attribute listing only the on-screen children.
    static func visibleChildrenAttribute(for role: String) -> String? {
        switch role {
        case "AXTable", "AXOutline", "AXGrid": return "AXVisibleRows"
        case "AXList", "AXBrowser": return "AXVisibleChildren"
        default: return nil
        }
    }

    // MARK: - Reading

    private static let stringTypeID = CFStringGetTypeID()
    private static let numberTypeID = CFNumberGetTypeID()
    private static let booleanTypeID = CFBooleanGetTypeID()
    private static let arrayTypeID = CFArrayGetTypeID()
    private static let nullTypeID = CFNullGetTypeID()
    private static let axValueTypeID = AXValueGetTypeID()
    private static let elementTypeID = AXUIElementGetTypeID()

    /// Reads several attributes in one round trip. Missing or unsupported attributes come back as nil.
    static func copyValues(_ element: AXUIElement, _ attributes: CFArray) -> (values: [CFTypeRef?], error: AXError) {
        var raw: CFArray?
        let error = AXUIElementCopyMultipleAttributeValues(element, attributes, AXCopyMultipleAttributeOptions(), &raw)
        guard error == .success, let raw else { return ([], error == .success ? .failure : error) }
        let count = CFArrayGetCount(raw)
        var values = [CFTypeRef?](repeating: nil, count: count)
        for index in 0..<count {
            guard let pointer = CFArrayGetValueAtIndex(raw, index) else { continue }
            let object = Unmanaged<AnyObject>.fromOpaque(pointer).takeUnretainedValue()
            let type = CFGetTypeID(object)
            if type == nullTypeID { continue }
            // With no options, a failed attribute is reported in place as an AXValue of type .axError.
            if type == axValueTypeID, AXValueGetType(unsafeBitCast(object, to: AXValue.self)) == .axError { continue }
            values[index] = object
        }
        return (values, .success)
    }

    /// Reads and decodes a node batch: `nodeAttributeNames`, or with `light`, `lightNodeAttributeNames`
    /// (the node then comes back with `isPartial` set and no value or children).
    static func readNode(_ element: AXUIElement, attributes: CFArray,
                         light: Bool = false) -> (node: PerceptionAXNode?, error: AXError) {
        let (values, error) = copyValues(element, attributes)
        guard error == .success else { return (nil, error) }
        func slot(_ slot: NodeSlot) -> CFTypeRef? {
            slot.rawValue < values.count ? values[slot.rawValue] : nil
        }
        let role = string(slot(.role), limit: 64) ?? "AXUnknown"
        let subrole = string(slot(.subrole), limit: 64)
        let secure = isSecure(role: role, subrole: subrole)
        var frame: CGRect?
        if let origin = point(slot(.position)), let size = size(slot(.size)) {
            frame = CGRect(origin: origin, size: size)
        }
        let node = PerceptionAXNode(
            role: role,
            subrole: subrole,
            title: string(slot(.title)),
            detail: string(slot(.detail)),
            placeholder: string(slot(.placeholder)),
            help: string(slot(.help)),
            // The full batch fetches AXValue before the role is known; a secure field's value is
            // dropped here without ever being decoded. The light batch has AXNumberOfCharacters here.
            value: light || secure ? nil : valueText(slot(.value), limit: valueLimit),
            frame: frame,
            enabled: bool(slot(.enabled)) ?? true,
            focused: bool(slot(.focused)) ?? false,
            selected: bool(slot(.selected)) ?? false,
            children: light ? [] : elements(slot(.children)),
            isPartial: light,
            characterCount: light ? int(slot(.value)) : nil,
            valueLength: secure ? nil : (light ? int(slot(.value)) : stringLength(slot(.value)))
        )
        return (node, .success)
    }

    /// The value of a node from the light batch, as `valueText` shows it. Long text is read by
    /// range, so a terminal's scrollback or a whole document is never built and copied over IPC
    /// just to show its first line.
    static func readValue(_ element: AXUIElement, characterCount: Int?, limit: Int) -> (value: String?, error: AXError) {
        if let count = characterCount, count > wholeValueMaxCharacters {
            // A little past the limit, so the cut can still land on a character boundary.
            var range = CFRange(location: 0, length: min(count, limit + 16))
            if let parameter = AXValueCreate(.cfRange, &range) {
                var text: CFTypeRef?
                let error = AXUIElementCopyParameterizedAttributeValue(element, "AXStringForRange" as CFString,
                                                                       parameter, &text)
                if error == .success { return (string(text, limit: limit), .success) }
                if error == .cannotComplete { return (nil, error) }
            }
            // No range support: copy the whole value only while that is still cheap.
            guard count <= unrangedValueMaxCharacters else { return (nil, .success) }
        }
        var value: CFTypeRef?
        let error = AXUIElementCopyAttributeValue(element, "AXValue" as CFString, &value)
        return (error == .success ? valueText(value, limit: limit) : nil, error)
    }

    /// An attribute whose value is an element array (nil/empty on any failure).
    static func copyElements(_ element: AXUIElement, attribute: String) -> [AXUIElement] {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, attribute as CFString, &value) == .success else { return [] }
        return elements(value)
    }

    /// At most the first `maxCount` elements of an element-array attribute, so a container with
    /// thousands of children doesn't send them all over IPC.
    static func copyElements(_ element: AXUIElement, attribute: String,
                             maxCount: Int) -> (elements: [AXUIElement], error: AXError) {
        var array: CFArray?
        let error = AXUIElementCopyAttributeValues(element, attribute as CFString, 0, maxCount, &array)
        switch error {
        case .success:
            return (elements(array), .success)
        case .cannotComplete, .attributeUnsupported, .noValue:
            return ([], error)
        default:
            // An empty array is "out of range" for a ranged read, and some apps refuse ranged reads.
            var value: CFTypeRef?
            let plain = AXUIElementCopyAttributeValue(element, attribute as CFString, &value)
            return (plain == .success ? elements(value) : [], plain)
        }
    }

    // MARK: - Decoding

    /// The length of a CFString in UTF-16 units; nil for anything else.
    static func stringLength(_ value: CFTypeRef?) -> Int? {
        guard let value, CFGetTypeID(value) == stringTypeID else { return nil }
        return CFStringGetLength(unsafeBitCast(value, to: CFString.self))
    }

    /// A CFString as a Swift string, capped at `limit` UTF-16 units (on a character boundary).
    static func string(_ value: CFTypeRef?, limit: Int = 400) -> String? {
        guard let value, CFGetTypeID(value) == stringTypeID else { return nil }
        let string = unsafeBitCast(value, to: CFString.self)
        let length = CFStringGetLength(string)
        guard length > 0 else { return nil }
        if length <= limit { return string as String }
        let ns = string as NSString
        return ns.substring(with: ns.rangeOfComposedCharacterSequences(for: NSRange(location: 0, length: limit)))
    }

    /// Strings verbatim (capped), booleans as "1"/"0", numbers compactly. Other types are ignored.
    static func valueText(_ value: CFTypeRef?, limit: Int) -> String? {
        guard let value else { return nil }
        let type = CFGetTypeID(value)
        if type == stringTypeID { return string(value, limit: limit) }
        if type == booleanTypeID { return CFBooleanGetValue(unsafeBitCast(value, to: CFBoolean.self)) ? "1" : "0" }
        guard type == numberTypeID else { return nil }
        let number = unsafeBitCast(value, to: NSNumber.self)
        guard CFNumberIsFloatType(unsafeBitCast(value, to: CFNumber.self)) else { return number.stringValue }
        let double = number.doubleValue
        guard double.isFinite else { return nil }
        if double == double.rounded(), abs(double) < 1e15 { return String(Int64(double)) }
        return String(format: "%g", double)
    }

    static func bool(_ value: CFTypeRef?) -> Bool? {
        guard let value else { return nil }
        let type = CFGetTypeID(value)
        if type == booleanTypeID { return CFBooleanGetValue(unsafeBitCast(value, to: CFBoolean.self)) }
        if type == numberTypeID { return unsafeBitCast(value, to: NSNumber.self).boolValue }
        return nil
    }

    static func int(_ value: CFTypeRef?) -> Int? {
        guard let value, CFGetTypeID(value) == numberTypeID else { return nil }
        return unsafeBitCast(value, to: NSNumber.self).intValue
    }

    static func point(_ value: CFTypeRef?) -> CGPoint? {
        guard let axValue = axValue(value, type: .cgPoint) else { return nil }
        var point = CGPoint.zero
        guard AXValueGetValue(axValue, .cgPoint, &point), point.x.isFinite, point.y.isFinite,
              abs(point.x) < 100_000, abs(point.y) < 100_000 else { return nil }
        return point
    }

    static func size(_ value: CFTypeRef?) -> CGSize? {
        guard let axValue = axValue(value, type: .cgSize) else { return nil }
        var size = CGSize.zero
        guard AXValueGetValue(axValue, .cgSize, &size), size.width.isFinite, size.height.isFinite,
              size.width >= 0, size.height >= 0, size.width < 100_000, size.height < 100_000 else { return nil }
        return size
    }

    static func element(_ value: CFTypeRef?) -> AXUIElement? {
        guard let value, CFGetTypeID(value) == elementTypeID else { return nil }
        return unsafeBitCast(value, to: AXUIElement.self)
    }

    static func elements(_ value: CFTypeRef?) -> [AXUIElement] {
        guard let value, CFGetTypeID(value) == arrayTypeID else { return [] }
        let array = unsafeBitCast(value, to: CFArray.self)
        let count = CFArrayGetCount(array)
        var result: [AXUIElement] = []
        result.reserveCapacity(count)
        for index in 0..<count {
            guard let pointer = CFArrayGetValueAtIndex(array, index) else { continue }
            let object = Unmanaged<AnyObject>.fromOpaque(pointer).takeUnretainedValue()
            if CFGetTypeID(object) == elementTypeID {
                result.append(unsafeBitCast(object, to: AXUIElement.self))
            }
        }
        return result
    }

    private static func axValue(_ value: CFTypeRef?, type: AXValueType) -> AXValue? {
        guard let value, CFGetTypeID(value) == axValueTypeID else { return nil }
        let axValue = unsafeBitCast(value, to: AXValue.self)
        return AXValueGetType(axValue) == type ? axValue : nil
    }

    // MARK: - Text

    /// Label per the observation contract: title, else description, else placeholder, else help.
    static func label(of node: PerceptionAXNode) -> String {
        firstCleaned(node.title, node.detail, node.placeholder, node.help)
    }

    private static func firstCleaned(_ a: String?, _ b: String?, _ c: String?, _ d: String?) -> String {
        if let a { let t = clean(a); if !t.isEmpty { return t } }
        if let b { let t = clean(b); if !t.isEmpty { return t } }
        if let c { let t = clean(c); if !t.isEmpty { return t } }
        if let d { return clean(d) }
        return ""
    }

    /// Collapses whitespace runs to single spaces, trims, drops invisible / private-use
    /// characters (attachment markers, SF Symbols glyphs, bidi marks) and caps the length.
    static func clean(_ text: String, max: Int = 160) -> String {
        var scalars = String.UnicodeScalarView()
        var pendingSpace = false
        var count = 0
        var cut = false
        for scalar in text.unicodeScalars {
            let properties = scalar.properties
            if properties.isWhitespace || scalar.value == 0xFFFC {
                pendingSpace = !scalars.isEmpty
                continue
            }
            switch properties.generalCategory {
            case .control, .format, .privateUse, .surrogate, .unassigned:
                continue
            default:
                break
            }
            if count >= max {
                cut = true
                break
            }
            if pendingSpace {
                scalars.append(" ")
                pendingSpace = false
                count += 1
            }
            scalars.append(scalar)
            count += 1
        }
        if cut { scalars.append("…") }
        return String(scalars)
    }

    /// True if the text contains at least one letter or digit (skips "•", "|", "—" and the like).
    static func isMeaningful(_ text: String) -> Bool {
        text.unicodeScalars.contains { $0.properties.isAlphabetic || $0.properties.numericType != nil }
    }

    /// True if `text` only repeats (part of) an ancestor's label.
    static func isDuplicate(_ text: String, of label: String) -> Bool {
        guard !label.isEmpty else { return false }
        if text.caseInsensitiveCompare(label) == .orderedSame { return true }
        return text.count >= 3 && label.count <= 240 && label.range(of: text, options: .caseInsensitive) != nil
    }
}
