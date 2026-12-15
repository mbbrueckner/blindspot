import SwiftUI

struct SettingsView: View {
    @Environment(Settings.self) private var settings

    var body: some View {
        @Bindable var settings = settings
        Form {
            Picker("Warning range", selection: $settings.warnRangeM) {
                ForEach(Settings.warnRanges, id: \.self) { Text("\(Int($0)) meters").tag($0) }
            }
            .accessibilityHint("Obstacles farther away are not announced")
            Toggle("Demo mode", isOn: $settings.demoMode)
                .accessibilityHint("Plays scripted obstacles instead of using the camera")
            Section("About") {
                Text("Blind Spot complements the long cane and does not replace it.")
            }
        }
        .navigationTitle("Settings")
        .navigationBarTitleDisplayMode(.inline)
    }
}
