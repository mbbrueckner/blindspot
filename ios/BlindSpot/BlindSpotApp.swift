import SwiftUI

@main
struct BlindSpotApp: App {
    var body: some Scene {
        WindowGroup {
            RootView()
                .environment(AppModel.settings)
                .environment(AppModel.session)
        }
    }
}
