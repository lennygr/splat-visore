import CoreGraphics
import CoreVideo
import Foundation
import UIKit
import Vision

/// "Guarda e pizzica": riconosce il pizzico (pollice e indice uniti) della mano davanti alla
/// fotocamera posteriore, con la posa della mano di Vision. Lavora su una coda separata,
/// un'immagine alla volta, per non rallentare il visore.
final class PinchDetector: @unchecked Sendable {
    private let queue = DispatchQueue(label: "splatvisore.pinch", qos: .userInteractive)
    private let request: VNDetectHumanHandPoseRequest = {
        let request = VNDetectHumanHandPoseRequest()
        request.maximumHandCount = 1
        return request
    }()
    /// Solo sul main thread.
    private var busy = false
    /// Solo sulla coda: stato con isteresi (si chiude sotto 0,3, si riapre sopra 0,5).
    private var pinching = false

    /// Sul main thread: (mano visibile, pizzico in corso).
    var onUpdate: ((Bool, Bool) -> Void)?

    /// Da chiamare sul main thread; se l'analisi precedente non è finita, l'immagine viene saltata.
    func submit(_ pixelBuffer: CVPixelBuffer, orientation: CGImagePropertyOrientation) {
        guard !busy else { return }
        busy = true
        queue.async { [self] in
            let (hand, pinch) = detect(pixelBuffer, orientation: orientation)
            DispatchQueue.main.async { [self] in
                busy = false
                onUpdate?(hand, pinch)
            }
        }
    }

    private func detect(_ buffer: CVPixelBuffer, orientation: CGImagePropertyOrientation) -> (Bool, Bool) {
        let handler = VNImageRequestHandler(cvPixelBuffer: buffer, orientation: orientation, options: [:])
        guard (try? handler.perform([request])) != nil,
              let hand = request.results?.first,
              let thumb = try? hand.recognizedPoint(.thumbTip),
              let index = try? hand.recognizedPoint(.indexTip),
              let wrist = try? hand.recognizedPoint(.wrist),
              let indexBase = try? hand.recognizedPoint(.indexMCP),
              thumb.confidence > 0.4, index.confidence > 0.4,
              wrist.confidence > 0.3, indexBase.confidence > 0.3 else {
            pinching = false
            return (false, false)
        }
        // Distanza pollice–indice rispetto alla grandezza della mano (polso–base dell'indice).
        let size = hypot(wrist.location.x - indexBase.location.x, wrist.location.y - indexBase.location.y)
        guard size > 0.02 else { return (true, pinching) }
        let gap = hypot(thumb.location.x - index.location.x, thumb.location.y - index.location.y) / size
        pinching = pinching ? gap < 0.5 : gap < 0.3
        return (true, pinching)
    }
}

/// Mirino al centro di ciascuna lente: bianco tenue = nessuna mano, bianco = mano vista,
/// verde = pizzico.
final class ReticleView: UIView {
    enum State { case idle, hand, pinch }

    /// Centri delle lenti come frazioni dello schermo (da sinistra, dall'alto).
    var centers: [CGPoint] = [CGPoint(x: 0.25, y: 0.5), CGPoint(x: 0.75, y: 0.5)] {
        didSet { setNeedsLayout() }
    }

    var state: State = .idle {
        didSet { updateColor() }
    }

    private let dots = [UIView(), UIView()]
    private let size: CGFloat = 10

    override init(frame: CGRect) {
        super.init(frame: frame)
        isUserInteractionEnabled = false
        backgroundColor = .clear
        for dot in dots {
            dot.layer.cornerRadius = size / 2
            dot.layer.borderWidth = 1.5
            addSubview(dot)
        }
        updateColor()
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) non usato") }

    override func layoutSubviews() {
        super.layoutSubviews()
        for (dot, center) in zip(dots, centers) {
            dot.frame = CGRect(x: center.x * bounds.width - size / 2, y: center.y * bounds.height - size / 2,
                               width: size, height: size)
        }
    }

    private func updateColor() {
        let color: UIColor
        switch state {
        case .idle: color = UIColor.white.withAlphaComponent(0.35)
        case .hand: color = UIColor.white.withAlphaComponent(0.9)
        case .pinch: color = UIColor.systemGreen
        }
        for dot in dots {
            dot.layer.borderColor = color.cgColor
            dot.backgroundColor = state == .pinch ? color : .clear
        }
    }
}
