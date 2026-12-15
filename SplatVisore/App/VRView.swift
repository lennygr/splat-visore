import ImageIO
import MetalKit
import QuartzCore
import SwiftUI
import UIKit

/// Vista a schermo intero per il visore: MTKView + gesti
/// (tocco = ricentra, tieni premuto = cammina in avanti, due dita = esci;
/// con la mano davanti alla fotocamera: pizzico tenuto = cammina, doppio pizzico = ricentra).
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
        let walk = UILongPressGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.walk(_:)))
        walk.minimumPressDuration = 0.25
        walk.numberOfTouchesRequired = 1
        tap.require(toFail: walk)
        view.addGestureRecognizer(tap)
        view.addGestureRecognizer(exit)
        view.addGestureRecognizer(walk)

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
        var tracker: WalkingTracker?
        var renderer: StereoRenderer?
        private var arTracker: ARKitHeadTracker?
        private var pinch: PinchDetector?
        private var pinchTimer: Timer?
        private var reticle: ReticleView?
        private weak var view: MTKView?
        private var pinchStart: CFTimeInterval?
        private var walkingByPinch = false
        private var lastShortPinch: CFTimeInterval = 0

        init(onExit: @escaping () -> Void) {
            self.onExit = onExit
        }

        func start(view: MTKView, scene: LoadedScene, settings: ViewerSettings) {
            UIApplication.shared.isIdleTimerDisabled = true
            Orientation.lock(.landscape)
            self.view = view
            let base: HeadPoseProvider
            if settings.positionTracking && ARKitHeadTracker.isSupported {
                let ar = ARKitHeadTracker()
                arTracker = ar
                base = ar
            } else {
                base = MotionHeadTracker()
            }
            let tracker = WalkingTracker(inner: base)
            tracker.zone = scene.zone
            self.tracker = tracker
            tracker.start()
            if settings.pinchGesture, arTracker != nil {
                startPinch(on: view)
            }
            guard let device = MTLCreateSystemDefaultDevice() else { return }
            Task { @MainActor in
                do {
                    let renderer = try await StereoRenderer.make(device: device, view: view,
                                                                 splats: scene.splats,
                                                                 generated: scene.generated,
                                                                 far: scene.far,
                                                                 settings: settings,
                                                                 tracker: tracker,
                                                                 fog: scene.fog)
                    renderer.onSnapshot = scene.onSnapshot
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
            pinchTimer?.invalidate()
            pinchTimer = nil
            pinch = nil
            tracker?.isWalking = false
            tracker?.stop()
            UIApplication.shared.isIdleTimerDisabled = false
            Orientation.lock(.portrait)
        }

        @objc func recenter() {
            tracker?.recenter()
        }

        @objc func walk(_ gesture: UILongPressGestureRecognizer) {
            switch gesture.state {
            case .began, .changed:
                tracker?.isWalking = true
            default:
                tracker?.isWalking = false
            }
        }

        @objc func exit() {
            onExit()
        }

        // MARK: - Guarda e pizzica

        private func startPinch(on view: MTKView) {
            let reticle = ReticleView(frame: view.bounds)
            reticle.autoresizingMask = [.flexibleWidth, .flexibleHeight]
            view.addSubview(reticle)
            self.reticle = reticle

            let detector = PinchDetector()
            detector.onUpdate = { [weak self] hand, pinching in
                MainActor.assumeIsolated {
                    self?.pinchChanged(hand: hand, pinching: pinching)
                }
            }
            pinch = detector
            pinchTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 15, repeats: true) { [weak self] _ in
                MainActor.assumeIsolated {
                    self?.pollPinch()
                }
            }
        }

        private func pollPinch() {
            guard let pinch, let image = arTracker?.latestImage else { return }
            if let centers = renderer?.lensCenterFractions, reticle?.centers != centers {
                reticle?.centers = centers
            }
            // L'immagine ARKit è nel verso del sensore = schermo in orizzontale "destro".
            let orientation: CGImagePropertyOrientation =
                view?.window?.windowScene?.interfaceOrientation == .landscapeLeft ? .down : .up
            pinch.submit(image, orientation: orientation)
        }

        /// Pizzico tenuto oltre 0,35 s = cammina; due pizzichi brevi entro 0,7 s = ricentra.
        private func pinchChanged(hand: Bool, pinching: Bool) {
            reticle?.state = pinching ? .pinch : (hand ? .hand : .idle)
            let now = CACurrentMediaTime()
            if pinching {
                if pinchStart == nil { pinchStart = now }
                if let start = pinchStart, now - start > 0.35, !walkingByPinch {
                    walkingByPinch = true
                    tracker?.isWalking = true
                }
                return
            }
            guard let start = pinchStart else { return }
            pinchStart = nil
            if walkingByPinch {
                walkingByPinch = false
                tracker?.isWalking = false
            } else if now - start < 0.35 {
                if now - lastShortPinch < 0.7 {
                    lastShortPinch = 0
                    recenter()
                } else {
                    lastShortPinch = now
                }
            }
        }
    }
}
