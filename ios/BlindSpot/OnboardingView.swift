import SwiftUI

/// First start: short safety text, then the one-time camera height.
struct OnboardingView: View {
    @Environment(Settings.self) private var settings
    @State private var step = 0

    var body: some View {
        VStack(spacing: 24) {
            if step == 0 {
                Text("Welcome to Blind Spot").font(.largeTitle.bold()).accessibilityAddTraits(.isHeader)
                Text("Blind Spot warns you about obstacles ahead with beeps. Beeps on the left or right tell the direction. Faster beeps mean closer. It complements your long cane and does not replace it.")
                Text("Wear the phone on your chest, camera facing forward, screen towards your body. Open-ear headphones keep surrounding sounds audible.")
                Spacer()
                Button("Continue") { step = 1 }
                    .buttonStyle(.borderedProminent).controlSize(.large)
            } else {
                Text("Camera height").font(.largeTitle.bold()).accessibilityAddTraits(.isHeader)
                Text("Measure or estimate how high the camera is above the ground when you wear the phone.")
                CameraHeightControl()
                Spacer()
                Button("Done") { settings.onboarded = true }
                    .buttonStyle(.borderedProminent).controlSize(.large)
            }
        }
        .font(.title3)
        .padding()
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .onChange(of: step) { _, _ in AccessibilityNotification.ScreenChanged().post() }
    }
}

struct CameraHeightView: View {
    var body: some View {
        VStack(spacing: 24) {
            Text("Measure or estimate how high the camera is above the ground when you wear the phone.")
            CameraHeightControl()
            Spacer()
        }
        .font(.title3)
        .padding()
        .navigationTitle("Camera height")
        .navigationBarTitleDisplayMode(.inline)
    }
}

/// One adjustable element: swipe up and down with VoiceOver, plus and minus for everyone else.
struct CameraHeightControl: View {
    @Environment(Settings.self) private var settings
    private let step = 5
    @ScaledMetric private var icon = 52.0
    @ScaledMetric private var number = 44.0

    private func change(_ delta: Int) {
        settings.cameraHeightCm = min(max(settings.cameraHeightCm + delta, Settings.heightRange.lowerBound), Settings.heightRange.upperBound)
    }

    var body: some View {
        HStack(spacing: 24) {
            Button { change(-step) } label: { Image(systemName: "minus.circle.fill").font(.system(size: icon)) }
            Text("\(settings.cameraHeightCm) cm").font(.system(size: number, weight: .bold)).monospacedDigit().minimumScaleFactor(0.5)
            Button { change(step) } label: { Image(systemName: "plus.circle.fill").font(.system(size: icon)) }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Camera height")
        .accessibilityValue("\(settings.cameraHeightCm) centimeters")
        .accessibilityHint("Swipe up or down to change")
        .accessibilityAdjustableAction { direction in
            change(direction == .increment ? step : -step)
        }
    }
}
