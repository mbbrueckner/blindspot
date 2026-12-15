import SwiftUI

struct HomeView: View {
    @Environment(Settings.self) private var settings
    @Environment(DetectionSession.self) private var session

    var body: some View {
        VStack(spacing: 24) {
            Text("Blind Spot").font(.largeTitle.bold()).accessibilityAddTraits(.isHeader)
            Text("Warns about obstacles ahead with sound. It complements your long cane and does not replace it.")
                .multilineTextAlignment(.center)
            Button {
                session.start()
            } label: {
                Text("Start").font(.title.bold()).frame(maxWidth: .infinity, minHeight: 88)
            }
            .buttonStyle(.borderedProminent)
            .accessibilityLabel("Start Blind Spot")
            .accessibilityHint("Double tap. You can also two-finger double tap anywhere.")

            Form {
                NavigationLink {
                    CameraHeightView()
                } label: {
                    LabeledContent("Camera height", value: "\(settings.cameraHeightCm) cm")
                }
                .accessibilityElement(children: .combine)
                NavigationLink("Settings") { SettingsView() }
                NavigationLink("Demo view") { DemoView() }
            }
            .scrollContentBackground(.hidden)
        }
        .padding()
        .navigationBarTitleDisplayMode(.inline)
    }
}
