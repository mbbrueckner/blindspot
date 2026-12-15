import SwiftUI

/// For the team (WP 4.1), not for the user: camera image, nearest alert, latency.
struct DemoView: View {
    @Environment(Settings.self) private var settings
    @Environment(DetectionSession.self) private var session

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            ZStack {
                if settings.demoMode {
                    Color.gray.opacity(0.3)
                    Text("No camera in demo mode").foregroundStyle(.secondary)
                } else {
                    CameraPreview(session: session.camera.session)
                }
                if let a = session.alert { thirds(a) }
            }
            .aspectRatio(3 / 4, contentMode: .fit)
            .clipShape(RoundedRectangle(cornerRadius: 12))

            Text(session.alert.map { "\($0.direction.spoken), \(String(format: "%.1f", $0.distanceM)) m" } ?? "No alert")
                .font(.title2.bold())
            Text("Latency \(String(format: "%.1f", session.latencyMs)) ms")
            Text(session.isActive ? "Running" : "Start from the home screen to see live values")
                .foregroundStyle(.secondary)
            Spacer()
        }
        .padding()
        .navigationTitle("Demo view")
        .navigationBarTitleDisplayMode(.inline)
    }

    /// Highlights the image third the alert comes from.
    private func thirds(_ a: Alert) -> some View {
        HStack(spacing: 0) {
            ForEach(Direction.allCases, id: \.self) { d in
                Rectangle().fill(d == a.direction ? Color.red.opacity(0.4) : .clear)
            }
        }
        .accessibilityHidden(true)
    }
}
