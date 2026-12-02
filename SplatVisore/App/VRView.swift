import MetalKit
import SwiftUI

/// Vista a schermo intero per il visore: MTKView + gesti (tocco = ricentra, due dita = esci).
struct VRView: UIViewRepresentable {
    let scene: LoadedScene
    let settings: ViewerSettings
    let onExit: () -> Void

    func makeCoordinator() -> Coordinator {
        Coordinator(onExit: onExit)
    }

    func makeUIView(context: Context) -> MTKView {
        let view = MTKView(frame: .zero)
        view.backgroundColor = .black
        view.isMultipleTouchEnabled = true

        let tap = UITapGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.recenter))
        tap.numberOfTouchesRequired = 1
        let exit = UITapGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.exit))
        exit.numberOfTouchesRequired = 2
        view.addGestureRecognizer(tap)
        view.addGestureRecognizer(exit)

        context.coordinator.start(view: view, scene: scene, settings: settings)
        return view
    }

    func updateUIView(_ uiView: MTKView, context: Context) {
        context.coordinator.renderer?.settings = settings
    }

    static func dismantleUIView(_ uiView: MTKView, coordinator: Coordinator) {
        coordinator.stop()
    }

    @MainActor
    final class Coordinator: NSObject {
        let onExit: () -> Void
        let tracker = MotionHeadTracker()
        var renderer: StereoRenderer?

        init(onExit: @escaping () -> Void) {
            self.onExit = onExit
        }

        func start(view: MTKView, scene: LoadedScene, settings: ViewerSettings) {
            UIApplication.shared.isIdleTimerDisabled = true
            Orientation.lock(.landscape)
            tracker.start()
            guard let device = MTLCreateSystemDefaultDevice() else { return }
            Task { @MainActor in
                do {
                    let renderer = try await StereoRenderer.make(device: device, view: view,
                                                                 splats: scene.splats,
                                                                 settings: settings,
                                                                 tracker: tracker)
                    self.renderer = renderer
                    view.delegate = renderer
                    renderer.mtkView(view, drawableSizeWillChange: view.drawableSize)
                } catch {
                    print("Renderer non avviato: \(error)")
                    onExit()
                }
            }
        }

        func stop() {
            tracker.stop()
            UIApplication.shared.isIdleTimerDisabled = false
            Orientation.lock(.portrait)
        }

        @objc func recenter() {
            tracker.recenter()
        }

        @objc func exit() {
            onExit()
        }
    }
}
