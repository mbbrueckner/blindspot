import SwiftUI

struct RootView: View {
    @Environment(Settings.self) private var settings
    @Environment(DetectionSession.self) private var session

    var body: some View {
        @Bindable var session = session
        Group {
            if settings.onboarded {
                NavigationStack { HomeView() }
            } else {
                OnboardingView()
            }
        }
        .fullScreenCover(isPresented: Binding(get: { session.isActive }, set: { if !$0 { session.stop() } })) {
            RunningView()
        }
        // Main action: stop while running, start otherwise (only once set up).
        .accessibilityAction(.magicTap) {
            if session.isActive || settings.onboarded { session.magicTap() }
        }
    }
}
