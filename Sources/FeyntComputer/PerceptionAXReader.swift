import ApplicationServices
import CoreGraphics
import Foundation
import FeyntComputerCore
import os

/// A cancellation signal that blocking AX work can poll from any thread.
final class PerceptionCancelFlag: Sendable {
    private let state = OSAllocatedUnfairLock(initialState: false)

    var isCancelled: Bool { state.withLock { $0 } }

    func cancel() { state.withLock { $0 = true } }
}

/// The target app's top-level AX state. Read first (two round trips) so the engine can pick
/// the display and start a screenshot before the full traversal.
struct PerceptionAXAppState: @unchecked Sendable {
    var pid: pid_t
    /// False when the app did not answer in time (hung or busy); nothing else is filled in then.
    var responsive = true
    var focusedWindow: AXUIElement?
    /// The focused window's standard batch, reused as the traversal's first node.
    var focusedWindowNode: PerceptionAXNode?
    var windowTitle: String?
    var windowFrame: CGRect?
    /// Other windows, front to back, that may be dialogs or panels.
    var otherWindows: [AXUIElement] = []
    var menuBar: AXUIElement?
    var focusedElement: AXUIElement?
    /// Application children that are neither windows nor the menu bar (open context menus).
    var looseChildren: [AXUIElement] = []

    init(pid: pid_t) {
        self.pid = pid
    }
}

/// One element chosen for the observation, with its live AX handle.
struct PerceptionAXElement {
    var info: UIElementInfo
    var element: AXUIElement
}

/// The element list of one observation, already in id order.
struct PerceptionAXResult: @unchecked Sendable {
    var elements: [PerceptionAXElement] = []
    var truncated = false
}

/// Owns all Accessibility IPC on one serial queue: blocking AX calls never run on the main
/// thread or occupy Swift's cooperative pool, and traversals never overlap.
final class PerceptionAXWorker: @unchecked Sendable {
    /// How long to let a Chromium/Electron app build its tree after web accessibility is first switched on.
    private static let enableSettleSeconds: TimeInterval = 0.06

    private static let chromiumBundlePrefixes = [
        "com.google.Chrome", "com.microsoft.edgemac", "com.brave.Browser", "company.thebrowser.",
        "com.vivaldi.Vivaldi", "com.operasoftware.Opera", "org.chromium.Chromium",
    ]

    private let queue = DispatchQueue(label: "app.freefall.perception.ax", qos: .userInteractive)
    /// Pids whose web accessibility has been requested. Only touched on `queue`.
    private var preparedPIDs = Set<pid_t>()

    /// Switches on web-content accessibility for `pid` (once per process), in the background.
    func prepare(pid: pid_t, bundleID: String?) {
        queue.async { _ = self.prepareOnQueue(pid: pid, bundleID: bundleID) }
    }

    /// Forgets a terminated process so a reused pid gets prepared again.
    func forget(pid: pid_t) {
        queue.async { self.preparedPIDs.remove(pid) }
    }

    func readApp(pid: pid_t, bundleID: String?) async -> PerceptionAXAppState {
        await perform { worker in worker.readAppOnQueue(pid: pid, bundleID: bundleID) }
    }

    func traverse(_ state: PerceptionAXAppState, display: CGRect, screens: [CGRect],
                  deadline: UInt64, cancel: PerceptionCancelFlag) async -> PerceptionAXResult {
        await perform { _ in
            PerceptionAXTraversal(state: state, display: display, screens: screens,
                                  deadline: deadline, cancel: cancel).run()
        }
    }

    private func perform<T: Sendable>(_ work: @escaping @Sendable (PerceptionAXWorker) -> T) async -> T {
        await withCheckedContinuation { continuation in
            queue.async { continuation.resume(returning: work(self)) }
        }
    }

    /// Returns true if an attribute was newly set successfully (the app is building its web tree now).
    private func prepareOnQueue(pid: pid_t, bundleID: String?) -> Bool {
        guard preparedPIDs.insert(pid).inserted else { return false }
        let app = AXUIElementCreateApplication(pid)
        // Electron and Chromium expose web content only on request; harmless elsewhere.
        let manual = AXUIElementSetAttributeValue(app, "AXManualAccessibility" as CFString, kCFBooleanTrue)
        var enhanced: AXError?
        if let bundleID, Self.chromiumBundlePrefixes.contains(where: { bundleID.hasPrefix($0) }) {
            enhanced = AXUIElementSetAttributeValue(app, "AXEnhancedUserInterface" as CFString, kCFBooleanTrue)
        }
        if manual == .cannotComplete, enhanced == nil || enhanced == .cannotComplete {
            // Still launching or busy: try again on the next observation.
            preparedPIDs.remove(pid)
            return false
        }
        return manual == .success || enhanced == .success
    }

    private func readAppOnQueue(pid: pid_t, bundleID: String?) -> PerceptionAXAppState {
        if prepareOnQueue(pid: pid, bundleID: bundleID) {
            Thread.sleep(forTimeInterval: Self.enableSettleSeconds)
        }
        var state = PerceptionAXAppState(pid: pid)
        let app = AXUIElementCreateApplication(pid)
        let (values, error) = PerceptionAX.copyValues(app, PerceptionAX.appAttributeNames as CFArray)
        guard error == .success else {
            state.responsive = error != .cannotComplete
            return state
        }
        func slot(_ slot: PerceptionAX.AppSlot) -> CFTypeRef? {
            slot.rawValue < values.count ? values[slot.rawValue] : nil
        }
        let windows = PerceptionAX.elements(slot(.windows))
        let menuBar = PerceptionAX.element(slot(.menuBar))
        state.menuBar = menuBar
        state.focusedElement = PerceptionAX.element(slot(.focusedElement))

        let focusedWindow = PerceptionAX.element(slot(.focusedWindow))
            ?? PerceptionAX.element(slot(.mainWindow))
            ?? firstVisibleWindow(windows)
        if let focusedWindow {
            let (node, readError) = PerceptionAX.readNode(focusedWindow, attributes: PerceptionAX.nodeAttributeNames as CFArray)
            if readError == .cannotComplete {
                state.responsive = false
                return state
            }
            state.focusedWindow = focusedWindow
            state.focusedWindowNode = node
            state.windowFrame = node?.usableFrame
            if let title = node?.title {
                let cleaned = PerceptionAX.clean(title, max: 200)
                state.windowTitle = cleaned.isEmpty ? nil : cleaned
            }
        }
        state.otherWindows = Array(windows.lazy.filter { window in
            focusedWindow.map { !CFEqual($0, window) } ?? true
        }.prefix(8))
        state.looseChildren = Array(PerceptionAX.elements(slot(.children)).lazy.filter { child in
            !windows.contains { CFEqual($0, child) }
                && !(menuBar.map { CFEqual($0, child) } ?? false)
                && !(focusedWindow.map { CFEqual($0, child) } ?? false)
        }.prefix(4))
        return state
    }

    /// Fallback root when the app reports no focused or main window: its frontmost window
    /// that isn't minimized (a minimized window still reports its old frame).
    private func firstVisibleWindow(_ windows: [AXUIElement]) -> AXUIElement? {
        for window in windows.prefix(3) {
            var minimized: CFTypeRef?
            let error = AXUIElementCopyAttributeValue(window, "AXMinimized" as CFString, &minimized)
            if error == .cannotComplete { return nil }
            if PerceptionAX.bool(minimized) != true { return window }
        }
        return nil
    }
}

/// Breadth-first walk of the target app's AX tree under a depth limit, a visit cap and a
/// time budget, followed by prioritization and reading-order id assignment.
/// Single use; runs on the AX queue only.
private final class PerceptionAXTraversal {
    private static let maxDepth = 30
    private static let maxVisits = 4000
    private static let maxQueued = 12_000
    private static let maxElements = 220
    private static let maxStaticTexts = 80
    private static let maxOpenMenuItems = 150
    /// Children counts above this make tables/lists ask for their visible children only.
    private static let largeContainerThreshold = 40
    /// Timed-out requests after which the app counts as not answering.
    private static let maxTimeouts = 3
    /// A queued-behind traversal still gets this much time.
    private static let minimumBudgetNanos: UInt64 = 50_000_000
    /// A row/heading waiting for a label accepts text from descendants at most this deep below it.
    private static let maxLabelOwnerDistance = 3
    /// Rows are grouped into one reading line when their centers are this close vertically.
    private static let lineTolerance: CGFloat = 8
    /// Of `maxElements`, how many sheet, dialog and popover elements are kept before the rest gets a turn.
    private static let maxLayerElements = 120
    /// Texts kept per sheet or dialog for its dialog text (it is cut at 200 characters anyway).
    private static let maxDialogTexts = 40
    /// Parents walked up from the focused element looking for the sheet or web dialog it is in.
    private static let maxLayerAncestorHops = 16

    private enum Context { case window, menuBar, menu }

    private enum Filter {
        case none
        /// Children of menu openers: only an open menu or list counts.
        case menusOnly
        /// Secondary windows: only sheets, dialogs, panels and popovers count.
        case auxiliaryWindow
    }

    private typealias Tier = ElementSelection.Tier

    private struct Item {
        var element: AXUIElement
        var preread: PerceptionAXNode?
        var depth: Int
        /// Visible region inherited from ancestors (window ∩ display ∩ scroll viewports).
        var clip: CGRect
        /// Region for floating elements (menus, sheets) below this root.
        var rootBounds: CGRect
        /// Nearest ancestor label, for skipping texts that only repeat it.
        var parentLabel: String
        /// Candidate index of a row/heading still looking for its label.
        var labelOwner: Int?
        var ownerDistance: Int
        var context: Context
        var filter: Filter
        /// Read with the light batch (a scroll area's content: often a text area or a big table).
        var lightRead: Bool
        /// The menu, popover, sheet or dialog this element is in.
        var layer: ElementLayer?
        /// Index in `dialogs` of the sheet, dialog or popover whose text this element belongs to.
        var dialogIndex: Int?
    }

    private struct Candidate {
        var element: AXUIElement
        var role: String
        var subrole: String?
        var label: String
        var value: String?
        /// The visible part of the element's frame.
        var frame: CGRect
        var enabled: Bool
        var focused: Bool
        var selected: Bool
        var isMenuBarItem: Bool
        var inOpenMenu: Bool
        var tier: Tier
        var needsLabel: Bool
        var layer: ElementLayer?
        var dialogIndex: Int?
        /// The full length of `value` (see `PerceptionAXNode.valueLength`).
        var valueLength: Int? = nil
    }

    /// The title and texts of one sheet, dialog or popover, gathered while walking it.
    private struct DialogTexts {
        var title: String?
        var texts: [String] = []
    }

    /// AX elements compared by identity (CFEqual), for cycle and duplicate protection.
    private struct ElementKey: Hashable {
        let element: AXUIElement

        static func == (lhs: ElementKey, rhs: ElementKey) -> Bool { CFEqual(lhs.element, rhs.element) }
        func hash(into hasher: inout Hasher) { hasher.combine(CFHash(element)) }
    }

    private let state: PerceptionAXAppState
    private let display: CGRect
    private let screensUnion: CGRect
    private let deadline: UInt64
    private let cancel: PerceptionCancelFlag
    private let nodeAttributes = PerceptionAX.nodeAttributeNames as CFArray
    private let lightNodeAttributes = PerceptionAX.lightNodeAttributeNames as CFArray
    private let labelAttributes = PerceptionAX.labelAttributeNames as CFArray

    private var queue: [Item] = []
    private var head = 0
    /// Elements inside a menu, popover, sheet or dialog, walked before `queue`: once one is found its
    /// subtree is read first, so a long page behind it can't use up the budget.
    private var layerQueue: [Item] = []
    private var layerHead = 0
    private var dialogs: [DialogTexts] = []
    private var seen = Set<ElementKey>()
    private var candidates: [Candidate] = []
    private var visits = 0
    private var timeouts = 0
    private var truncated = false
    private var sawFocusedElement = false
    private var focusedElementTimedOut = false

    init(state: PerceptionAXAppState, display: CGRect, screens: [CGRect], deadline: UInt64, cancel: PerceptionCancelFlag) {
        self.state = state
        self.display = display
        self.screensUnion = screens.reduce(display) { $0.union($1) }
        self.deadline = max(deadline, DispatchTime.now().uptimeNanoseconds + Self.minimumBudgetNanos)
        self.cancel = cancel
    }

    func run() -> PerceptionAXResult {
        seedRoots()
        walk()
        addFocusedElementIfMissed()
        return finish()
    }

    // MARK: - Walk

    private var budgetExhausted: Bool {
        visits >= Self.maxVisits || DispatchTime.now().uptimeNanoseconds >= deadline || cancel.isCancelled
    }

    /// Open menus first (they are modal), then the menu bar, the sheet or web dialog holding the focus,
    /// the focused window and any dialogs.
    private func seedRoots() {
        for child in state.looseChildren {
            enqueue(child, depth: 0, clip: screensUnion, rootBounds: screensUnion, context: .menu, filter: .menusOnly)
        }
        if let menuBar = state.menuBar {
            enqueue(menuBar, depth: 0, clip: screensUnion, rootBounds: screensUnion, context: .menuBar)
        }
        if let (layer, inPage) = layerAroundFocus() {
            // A web dialog is seeded without the page around it, so clip it to the window at least: what
            // lies outside it is scrolled out of the page, not visible. A sheet can be larger than its window.
            let clip = inPage ? (state.windowFrame?.intersection(display) ?? display) : display
            enqueue(layer, depth: 0, clip: clip.isNull ? display : clip, rootBounds: display, context: .window)
        }
        if let window = state.focusedWindow {
            enqueue(window, preread: state.focusedWindowNode, depth: 0, clip: display, rootBounds: display, context: .window)
        }
        for window in state.otherWindows {
            enqueue(window, depth: 0, clip: screensUnion, rootBounds: screensUnion, context: .window, filter: .auxiliaryWindow)
        }
    }

    /// The sheet, popover or web dialog the focused element is in (at most `maxLayerAncestorHops`
    /// parents up, stopping at a window or web page), so it is read first even on a deep web page.
    /// A dialog window is the focused window itself and needs no help. `inPage` is true for a web
    /// dialog (a group with an ARIA dialog subrole) rather than a sheet or popover.
    private func layerAroundFocus() -> (element: AXUIElement, inPage: Bool)? {
        guard var current = state.focusedElement else { return nil }
        let attributes = PerceptionAX.ancestorAttributeNames as CFArray
        for _ in 0..<Self.maxLayerAncestorHops {
            guard !budgetExhausted else { return nil }
            let (values, error) = PerceptionAX.copyValues(current, attributes)
            visits += 1
            if error == .cannotComplete { timeouts += 1 }
            guard error == .success else { return nil }
            func slot(_ slot: PerceptionAX.AncestorSlot) -> CFTypeRef? {
                slot.rawValue < values.count ? values[slot.rawValue] : nil
            }
            let role = PerceptionAX.string(slot(.role), limit: 64) ?? ""
            if role == "AXWindow" || role == "AXApplication" || role == "AXWebArea" { return nil }
            let layer = ElementLayers.layer(role: role, subrole: PerceptionAX.string(slot(.subrole), limit: 64))
            if let layer, layer != .menu { return (current, role != "AXSheet" && role != "AXPopover") }
            guard let parent = PerceptionAX.element(slot(.parent)) else { return nil }
            current = parent
        }
        return nil
    }

    private func enqueue(_ element: AXUIElement, preread: PerceptionAXNode? = nil, depth: Int, clip: CGRect,
                         rootBounds: CGRect, parentLabel: String = "", labelOwner: Int? = nil,
                         ownerDistance: Int = 0, context: Context, filter: Filter = .none, lightRead: Bool = false,
                         layer: ElementLayer? = nil, dialogIndex: Int? = nil) {
        guard queue.count - head + layerQueue.count - layerHead < Self.maxQueued else {
            truncated = true
            return
        }
        guard seen.insert(ElementKey(element: element)).inserted else { return }
        let item = Item(element: element, preread: preread, depth: depth, clip: clip, rootBounds: rootBounds,
                        parentLabel: parentLabel, labelOwner: labelOwner, ownerDistance: ownerDistance,
                        context: context, filter: filter, lightRead: lightRead, layer: layer, dialogIndex: dialogIndex)
        if layer != nil {
            layerQueue.append(item)
        } else {
            queue.append(item)
        }
    }

    /// The next element to read: layer elements first, then the rest in breadth-first order.
    private func nextItem() -> Item? {
        if layerHead < layerQueue.count {
            layerHead += 1
            return layerQueue[layerHead - 1]
        }
        if head < queue.count {
            head += 1
            return queue[head - 1]
        }
        return nil
    }

    private var hasQueuedItems: Bool { layerHead < layerQueue.count || head < queue.count }

    private func walk() {
        while hasQueuedItems {
            // Repeated timeouts mean the app stopped answering; don't burn the budget on it.
            if budgetExhausted || timeouts >= Self.maxTimeouts {
                truncated = true
                break
            }
            guard let item = nextItem() else { break }
            let node: PerceptionAXNode
            if let preread = item.preread {
                node = preread
            } else {
                // A whole document or scrollback in AXValue, or every row of a big table in
                // AXChildren, can take the app longer to build than the messaging timeout. Such
                // elements (and the focused one, often a text area) skip both in the batch, and
                // `process` fetches what it shows with a size limit.
                let isFocusedElement = state.focusedElement.map { CFEqual($0, item.element) } ?? false
                let light = item.lightRead || isFocusedElement
                let attributes = light ? lightNodeAttributes : nodeAttributes
                let (read, error) = PerceptionAX.readNode(item.element, attributes: attributes, light: light)
                visits += 1
                if error == .cannotComplete {
                    timeouts += 1
                    if isFocusedElement { focusedElementTimedOut = true }
                    if timeouts >= Self.maxTimeouts {
                        truncated = true
                        break
                    }
                    continue
                }
                guard let read else { continue }
                node = read
            }
            process(item, node)
        }
    }

    private func isFocused(_ element: AXUIElement, _ node: PerceptionAXNode) -> Bool {
        if let focused = state.focusedElement { return CFEqual(focused, element) }
        return node.focused
    }

    private func process(_ item: Item, _ node: PerceptionAXNode) {
        var node = node
        let role = node.role
        switch item.filter {
        case .none:
            break
        case .menusOnly:
            guard role == "AXMenu" || role == "AXList" else { return }
        case .auxiliaryWindow:
            guard PerceptionAX.isAuxiliaryWindow(role: role, subrole: node.subrole) else { return }
        }

        let focused = isFocused(item.element, node)
        if focused { sawFocusedElement = true }

        // Visibility. Anything with an area outside its clip is scrolled out or off screen:
        // skip it and its whole subtree. Zero-size containers are still walked.
        let floats = PerceptionAX.floatingRoles.contains(role)
        var visibleFrame: CGRect?
        var childClip = item.clip
        if let frame = node.usableFrame {
            let visible = frame.intersection(floats ? item.rootBounds : item.clip)
            guard !visible.isNull, visible.width >= 1, visible.height >= 1 else { return }
            visibleFrame = visible
            if floats {
                childClip = visible
            } else if PerceptionAX.clippingRoles.contains(role) {
                childClip = item.clip.intersection(frame)
            }
        } else if role == "AXMenu" || item.filter == .menusOnly {
            // A closed menu (or a combo box's hidden list) has no frame; its items are stale.
            return
        }

        let ownLabel = PerceptionAX.label(of: node)
        // A menu, popover, sheet or dialog: everything below is in it. A sheet, dialog or popover
        // also gathers its texts, so its buttons can be judged by what it says.
        var layer = item.layer
        var dialogIndex = item.dialogIndex
        let isFocusedWindow = role == "AXWindow" && (state.focusedWindow.map { CFEqual($0, item.element) } ?? false)
        if let ownLayer = ElementLayers.layer(role: role, subrole: node.subrole, isFocusedWindow: isFocusedWindow) {
            layer = ownLayer
            if ownLayer != .menu {
                dialogs.append(DialogTexts(title: ownLabel.isEmpty ? nil : ownLabel))
                dialogIndex = dialogs.count - 1
            }
        }
        // A light read left out the value and the children: fetch only what this node shows.
        var childrenPending = node.isPartial
        if node.isPartial {
            let showsValue = role == "AXStaticText" || (role == "AXCell" && ownLabel.isEmpty)
                || (visibleFrame != nil && PerceptionAX.valueRoles.contains(role))
            if showsValue { readDeferredValue(item.element, into: &node) }
            let labelsFromChildren = role == "AXMenuItem" || role == "AXMenuBarItem"
                || PerceptionAX.childLabelRoles.contains(role)
            if visibleFrame != nil, ownLabel.isEmpty, labelsFromChildren {
                node.children = readDeferredChildren(item.element, role: role)
                childrenPending = false
            }
        }
        let inMenu = item.context == .menu
        var descend = !PerceptionAX.leafRoles.contains(role)
        var childFilter = Filter.none
        var newOwner: Int?

        if role == "AXStaticText" {
            handleText(item, node, visibleFrame: visibleFrame, focused: focused, layer: layer)
            return
        } else if PerceptionAX.isInteractive(role: role, subrole: node.subrole) {
            guard let frame = visibleFrame else { return }
            let isMenuEntry = role == "AXMenuItem" || role == "AXMenuBarItem"
            if isMenuEntry, ownLabel.isEmpty, node.children.isEmpty { return } // separator
            // Name cells of Finder-style rows are text fields; their text labels the row instead.
            if role == "AXTextField", !focused, let owner = item.labelOwner, candidates[owner].label.isEmpty,
               let value = node.value.map({ PerceptionAX.clean($0) }), PerceptionAX.isMeaningful(value) {
                candidates[owner].label = value
                return
            }
            var label = ownLabel
            if label.isEmpty, PerceptionAX.childLabelRoles.contains(role) {
                label = labelFromChildren(node.children)
            }
            add(Candidate(element: item.element, role: role, subrole: node.subrole, label: label,
                          value: PerceptionAX.valueRoles.contains(role) ? node.value : nil,
                          frame: frame, enabled: node.enabled, focused: focused, selected: node.selected,
                          isMenuBarItem: item.context == .menuBar && role == "AXMenuBarItem",
                          inOpenMenu: inMenu, tier: .interactive, needsLabel: false,
                          layer: layer, dialogIndex: dialogIndex,
                          valueLength: PerceptionAX.valueRoles.contains(role) ? node.valueLength : nil))
            switch role {
            case "AXMenuBarItem", "AXMenuItem":
                // Only a selected (highlighted) entry has its menu or submenu open.
                descend = node.selected
                childFilter = .menusOnly
            case "AXPopUpButton", "AXMenuButton", "AXComboBox":
                descend = true
                childFilter = .menusOnly
            default:
                descend = false
            }
        } else {
            switch role {
            case "AXRow", "AXHeading":
                if let frame = visibleFrame {
                    let index = add(Candidate(element: item.element, role: role, subrole: node.subrole,
                                              label: ownLabel, value: nil, frame: frame, enabled: node.enabled,
                                              focused: focused, selected: node.selected, isMenuBarItem: false,
                                              inOpenMenu: inMenu, tier: .structure, needsLabel: ownLabel.isEmpty,
                                              layer: layer, dialogIndex: dialogIndex))
                    if ownLabel.isEmpty { newOwner = index }
                }
            case "AXCell":
                var text = ownLabel
                if text.isEmpty, let value = node.value { text = PerceptionAX.clean(value) }
                if PerceptionAX.isMeaningful(text) {
                    if let owner = item.labelOwner, candidates[owner].label.isEmpty {
                        candidates[owner].label = text
                    } else if let frame = visibleFrame, !isDuplicate(text, item) {
                        add(Candidate(element: item.element, role: role, subrole: node.subrole, label: text,
                                      value: nil, frame: frame, enabled: node.enabled, focused: focused,
                                      selected: node.selected, isMenuBarItem: false, inOpenMenu: inMenu,
                                      tier: .structure, needsLabel: false, layer: layer, dialogIndex: dialogIndex))
                    }
                }
            case "AXImage":
                if let frame = visibleFrame, PerceptionAX.isMeaningful(ownLabel), !isDuplicate(ownLabel, item) {
                    add(Candidate(element: item.element, role: role, subrole: node.subrole, label: ownLabel,
                                  value: nil, frame: frame, enabled: node.enabled, focused: focused,
                                  selected: node.selected, isMenuBarItem: false, inOpenMenu: inMenu,
                                  tier: .structure, needsLabel: false, layer: layer, dialogIndex: dialogIndex))
                }
            default:
                break
            }
        }

        guard descend, item.depth < Self.maxDepth else { return }
        var children = node.children
        if childrenPending {
            children = readDeferredChildren(item.element, role: role)
        } else if children.count > Self.largeContainerThreshold,
                  let attribute = PerceptionAX.visibleChildrenAttribute(for: role) {
            let visible = PerceptionAX.copyElements(item.element, attribute: attribute)
            visits += 1
            if !visible.isEmpty { children = visible }
        }
        guard !children.isEmpty else { return }
        let owner: Int?
        let distance: Int
        if let newOwner {
            owner = newOwner
            distance = 0
        } else if let inherited = item.labelOwner, item.ownerDistance < Self.maxLabelOwnerDistance {
            owner = inherited
            distance = item.ownerDistance + 1
        } else {
            owner = nil
            distance = 0
        }
        let context: Context = role == "AXMenu" ? .menu : (role == "AXMenuBar" ? .menuBar : item.context)
        let parentLabel = ownLabel.isEmpty ? item.parentLabel : ownLabel
        // A scroll area's content is where text areas and big tables live.
        let lightChildren = role == "AXScrollArea"
        for child in children {
            enqueue(child, depth: item.depth + 1, clip: childClip, rootBounds: item.rootBounds,
                    parentLabel: parentLabel, labelOwner: owner, ownerDistance: distance,
                    context: context, filter: childFilter, lightRead: lightChildren,
                    layer: layer, dialogIndex: dialogIndex)
        }
    }

    /// The value a light read left out (never read for secure fields).
    private func readDeferredValue(_ element: AXUIElement, into node: inout PerceptionAXNode) {
        guard !PerceptionAX.isSecure(role: node.role, subrole: node.subrole) else { return }
        visits += 1
        let (value, error) = PerceptionAX.readValue(element, characterCount: node.characterCount,
                                                    limit: PerceptionAX.valueLimit)
        if error == .cannotComplete { timeouts += 1 }
        node.value = value
    }

    /// The children a light read left out. A big table or list gives only its visible rows,
    /// without first sending every row; anything else is capped at what the queue could take.
    private func readDeferredChildren(_ element: AXUIElement, role: String) -> [AXUIElement] {
        let visibleAttribute = PerceptionAX.visibleChildrenAttribute(for: role)
        visits += 1
        let (children, error) = PerceptionAX.copyElements(
            element, attribute: "AXChildren",
            maxCount: visibleAttribute == nil ? Self.maxQueued : Self.largeContainerThreshold + 1)
        if error == .cannotComplete { timeouts += 1 }
        guard children.count > Self.largeContainerThreshold, let visibleAttribute else { return children }
        visits += 1
        let visible = PerceptionAX.copyElements(element, attribute: visibleAttribute)
        if !visible.isEmpty { return visible }
        visits += 1
        return PerceptionAX.copyElements(element, attribute: "AXChildren", maxCount: Self.maxQueued).elements
    }

    private func handleText(_ item: Item, _ node: PerceptionAXNode, visibleFrame: CGRect?, focused: Bool,
                            layer: ElementLayer?) {
        let text = PerceptionAX.clean(node.value ?? node.title ?? node.detail ?? "")
        guard PerceptionAX.isMeaningful(text) else { return }
        // Before the label and duplicate checks below: a sheet's message often labels a row or repeats
        // its title, and must still count as what the sheet says.
        if let index = item.dialogIndex, dialogs[index].texts.count < Self.maxDialogTexts {
            dialogs[index].texts.append(text)
        }
        if let owner = item.labelOwner, candidates[owner].label.isEmpty {
            candidates[owner].label = text
            return
        }
        guard let frame = visibleFrame, !isDuplicate(text, item) else { return }
        add(Candidate(element: item.element, role: node.role, subrole: node.subrole, label: text, value: nil,
                      frame: frame, enabled: node.enabled, focused: focused, selected: node.selected,
                      isMenuBarItem: false, inOpenMenu: item.context == .menu, tier: .text, needsLabel: false,
                      layer: layer, dialogIndex: item.dialogIndex))
    }

    /// Repeats the nearest labeled ancestor, or the row/heading this text belongs to.
    private func isDuplicate(_ text: String, _ item: Item) -> Bool {
        if PerceptionAX.isDuplicate(text, of: item.parentLabel) { return true }
        if let owner = item.labelOwner { return PerceptionAX.isDuplicate(text, of: candidates[owner].label) }
        return false
    }

    /// First child text (or image description) of an unlabeled control, at most two levels down.
    private func labelFromChildren(_ children: [AXUIElement]) -> String {
        var level = Array(children.prefix(4))
        var reads = 0
        for _ in 0..<2 where !level.isEmpty {
            var next: [AXUIElement] = []
            for child in level {
                guard reads < 6, !budgetExhausted else { return "" }
                reads += 1
                visits += 1
                let (values, error) = PerceptionAX.copyValues(child, labelAttributes)
                guard error == .success else { continue }
                func slot(_ slot: PerceptionAX.LabelSlot) -> CFTypeRef? {
                    slot.rawValue < values.count ? values[slot.rawValue] : nil
                }
                let role = PerceptionAX.string(slot(.role), limit: 64) ?? ""
                let text: String?
                switch role {
                case "AXStaticText":
                    text = PerceptionAX.valueText(slot(.value), limit: 400)
                        ?? PerceptionAX.string(slot(.title)) ?? PerceptionAX.string(slot(.detail))
                case "AXImage":
                    text = PerceptionAX.string(slot(.detail)) ?? PerceptionAX.string(slot(.title))
                default:
                    text = PerceptionAX.string(slot(.title)) ?? PerceptionAX.string(slot(.detail))
                }
                if let text {
                    let cleaned = PerceptionAX.clean(text)
                    if PerceptionAX.isMeaningful(cleaned) { return cleaned }
                }
                next.append(contentsOf: PerceptionAX.elements(slot(.children)).prefix(3))
            }
            level = next
        }
        return ""
    }

    /// The focused control matters most; if the budget ran out before reaching it, read it directly
    /// (light, so a big text area costs no more than a small one). Not if reading it already timed
    /// out or the app stopped answering: that would only wait out the timeout again.
    private func addFocusedElementIfMissed() {
        guard !sawFocusedElement, !focusedElementTimedOut, timeouts < Self.maxTimeouts,
              let element = state.focusedElement, !cancel.isCancelled else { return }
        let (read, _) = PerceptionAX.readNode(element, attributes: lightNodeAttributes, light: true)
        guard var node = read, PerceptionAX.isInteractive(role: node.role, subrole: node.subrole),
              let frame = node.usableFrame else { return }
        let visible = frame.intersection(state.windowFrame?.intersection(screensUnion) ?? screensUnion)
        guard !visible.isNull, visible.width >= 1, visible.height >= 1 else { return }
        if PerceptionAX.valueRoles.contains(node.role), !cancel.isCancelled {
            readDeferredValue(element, into: &node)
        }
        add(Candidate(element: element, role: node.role, subrole: node.subrole, label: PerceptionAX.label(of: node),
                      value: PerceptionAX.valueRoles.contains(node.role) ? node.value : nil, frame: visible,
                      enabled: node.enabled, focused: true, selected: node.selected, isMenuBarItem: false,
                      inOpenMenu: false, tier: .interactive, needsLabel: false, layer: nil, dialogIndex: nil,
                      valueLength: PerceptionAX.valueRoles.contains(node.role) ? node.valueLength : nil))
    }

    @discardableResult
    private func add(_ candidate: Candidate) -> Int {
        candidates.append(candidate)
        return candidates.count - 1
    }

    // MARK: - Selection and ordering

    private func finish() -> PerceptionAXResult {
        // A row or heading that never found any text tells the model nothing.
        let pool = candidates.filter { !($0.needsLabel && $0.label.isEmpty) }

        let menuBar = pool.filter(\.isMenuBarItem).sorted { $0.frame.minX < $1.frame.minX }
        var openMenu = Self.readingOrder(pool.filter { $0.inOpenMenu && !$0.isMenuBarItem })
        if openMenu.count > Self.maxOpenMenuItems {
            openMenu.removeSubrange(Self.maxOpenMenuItems...)
            truncated = true
        }
        // Sheets, dialogs and popovers come next, ahead of the window behind them (`ElementSelection`).
        let others = pool.filter { !$0.inOpenMenu && !$0.isMenuBarItem }
        let rest = Self.readingOrder(others.filter { $0.layer != nil }) + Self.readingOrder(others.filter { $0.layer == nil })

        // Fill the remaining budget by priority: layer elements, then focused, interactive, structure, a few texts.
        let selection = ElementSelection.choose(
            rest.map { ElementSelection.Entry(layered: $0.layer != nil, focused: $0.focused, tier: $0.tier,
                                              label: $0.label, frame: $0.frame) },
            budget: Self.maxElements - menuBar.count - openMenu.count,
            layerBudget: Self.maxLayerElements, maxTexts: Self.maxStaticTexts)
        if selection.truncated { truncated = true }

        let ordered = menuBar + openMenu + selection.chosen.map { rest[$0] }
        var dialogTexts: [Int: String?] = [:]
        func dialogText(_ index: Int?) -> String? {
            guard let index else { return nil }
            if let cached = dialogTexts[index] { return cached }
            let text = ElementLayers.dialogText(title: dialogs[index].title, texts: dialogs[index].texts)
            dialogTexts[index] = text
            return text
        }
        let elements = ordered.enumerated().map { offset, candidate in
            PerceptionAXElement(
                info: UIElementInfo(id: offset + 1, role: candidate.role, subrole: candidate.subrole,
                                    label: candidate.label, value: candidate.value, frame: candidate.frame,
                                    enabled: candidate.enabled, focused: candidate.focused,
                                    selected: candidate.selected, isMenuBarItem: candidate.isMenuBarItem,
                                    layer: candidate.layer, dialog: dialogText(candidate.dialogIndex),
                                    valueLength: candidate.valueLength),
                element: candidate.element)
        }
        return PerceptionAXResult(elements: elements, truncated: truncated)
    }

    /// Top-to-bottom lines (centers within `lineTolerance` of the line's first element), left to right within a line.
    private static func readingOrder(_ items: [Candidate]) -> [Candidate] {
        guard items.count > 1 else { return items }
        let byY = items.sorted { $0.frame.midY < $1.frame.midY }
        var result: [Candidate] = []
        result.reserveCapacity(items.count)
        var line: [Candidate] = []
        var lineY = byY[0].frame.midY
        for item in byY {
            if item.frame.midY - lineY > lineTolerance {
                result.append(contentsOf: line.sorted { $0.frame.minX < $1.frame.minX })
                line.removeAll(keepingCapacity: true)
                lineY = item.frame.midY
            }
            line.append(item)
        }
        result.append(contentsOf: line.sorted { $0.frame.minX < $1.frame.minX })
        return result
    }
}
