import AppIntents

/// One shared settings and session, so App Intents (Siri, Back Tap via Shortcuts) reach the running app.
@MainActor
enum AppModel {
    static let settings = Settings()
    static let session = DetectionSession(settings: settings)
}

struct StartBlindSpotIntent: AppIntent {
    static let title: LocalizedStringResource = "Start Blind Spot"
    static let openAppWhenRun = true // the camera needs the app in the foreground

    @MainActor
    func perform() async throws -> some IntentResult {
        if AppModel.settings.onboarded { AppModel.session.start() }
        return .result()
    }
}

struct BlindSpotShortcuts: AppShortcutsProvider {
    static var appShortcuts: [AppShortcut] {
        AppShortcut(intent: StartBlindSpotIntent(), phrases: ["Start \(.applicationName)", "Activate \(.applicationName)"],
                    shortTitle: "Start", systemImageName: "waveform")
    }
}
