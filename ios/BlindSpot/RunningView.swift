import SwiftUI

/// Black, touch-locked screen while running. Stop: magic tap (handled in RootView) or hold for 2 seconds.
struct RunningView: View {
    @Environment(DetectionSession.self) private var session

    private var status: String {
        if let f = session.fault { return f.message }
        return session.state == .paused ? "Paused" : "Blind Spot active"
    }

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            Text(status)
                .font(.title2).foregroundStyle(session.fault == nil ? .gray : .orange)
                .multilineTextAlignment(.center).padding()
        }
        .contentShape(Rectangle())
        .onLongPressGesture(minimumDuration: 2) { session.stop() }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(status)
        .accessibilityHint("Two-finger double tap to stop or resume. Or double tap and hold.")
        .accessibilityAddTraits(.isButton)
        .accessibilityAction { session.stop() }
        .accessibilityAction(.magicTap) { session.magicTap() }
        .onChange(of: session.fault) { _, _ in AccessibilityNotification.LayoutChanged().post() }
        .statusBarHidden()
    }
}
