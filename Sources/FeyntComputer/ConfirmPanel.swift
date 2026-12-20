import AppKit
import SwiftUI

// @s5d:component comp.diana.computer-use.host
//
// The approval card for risky steps. Mechanics taken from Freefall's command bar:
// a non-activating panel (the user's app keeps focus and the keyboard), a click
// in the first 0.4 s is ignored (it was already on its way), a newer question
// declines the pending one, and stopping the task answers "no".

@MainActor
final class ConfirmPanel {
    static let shared = ConfirmPanel()

    private static let earlyClickGuard: TimeInterval = 0.4

    private var panel: NSPanel?
    private var pending: CheckedContinuation<Bool, Never>?
    private var shownAt = Date.distantPast

    func ask(_ question: String) async -> Bool {
        dismiss(answer: false)
        return await withCheckedContinuation { continuation in
            pending = continuation
            show(question)
        }
    }

    func dismiss(answer: Bool) {
        panel?.orderOut(nil)
        if let pending {
            self.pending = nil
            pending.resume(returning: answer)
        }
    }

    private func answer(_ value: Bool) {
        // A click that landed before the card was readable does not approve.
        if value, Date().timeIntervalSince(shownAt) < Self.earlyClickGuard { return }
        dismiss(answer: value)
    }

    private func show(_ question: String) {
        let view = ConfirmCard(question: question,
                               onCancel: { [weak self] in self?.answer(false) },
                               onContinue: { [weak self] in self?.answer(true) })
        let hosting = NSHostingView(rootView: view)
        let size = hosting.fittingSize
        let panel = self.panel ?? makePanel()
        panel.contentView = hosting
        let screen = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let origin = NSPoint(x: screen.midX - size.width / 2, y: screen.maxY - size.height - 300)
        panel.setFrame(NSRect(origin: origin, size: size), display: true)
        shownAt = Date()
        panel.orderFrontRegardless()
        self.panel = panel
    }

    private func makePanel() -> NSPanel {
        let panel = NSPanel(contentRect: .zero, styleMask: [.nonactivatingPanel, .borderless],
                            backing: .buffered, defer: true)
        panel.level = .statusBar
        panel.isFloatingPanel = true
        panel.becomesKeyOnlyIfNeeded = true
        panel.hidesOnDeactivate = false
        panel.backgroundColor = .clear
        panel.isOpaque = false
        panel.hasShadow = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        // Keep the card out of the loop's own screenshots.
        panel.sharingType = .none
        return panel
    }
}

private struct ConfirmCard: View {
    let question: String
    let onCancel: () -> Void
    let onContinue: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(question)
                .font(.system(size: 13, weight: .medium))
                .fixedSize(horizontal: false, vertical: true)
            HStack {
                Spacer()
                Button("Отмена", action: onCancel)
                Button("Продолжить", action: onContinue)
                    .buttonStyle(.borderedProminent)
            }
        }
        .padding(16)
        .frame(width: 340)
        .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(.regularMaterial))
    }
}
