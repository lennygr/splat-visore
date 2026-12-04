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

    /// Solo sulla coda: immagini consecutive senza mano. Per poche immagini si tiene lo stato,
    /// così un pizzico non si interrompe se Vision perde la mano per un istante.
    private var misses = 0
    private static let maxMisses = 4  // ~0,27 s a 15 Hz

    /// Ossa usate per stimare la grandezza della mano, con la lunghezza tipica rispetto a
    /// polso–base dell'indice (= 1). Basta che se ne veda una: il polso non è più obbligatorio
    /// (con la mano vicina alla fotocamera esce spesso dall'inquadratura).
    private static let bones: [(VNHumanHandPoseObservation.JointName, VNHumanHandPoseObservation.JointName, CGFloat)] = [
        (.wrist, .indexMCP, 1.0),
        (.indexMCP, .middleMCP, 0.25),
        (.indexMCP, .indexPIP, 0.48),
        (.indexPIP, .indexDIP, 0.28),
        (.middleMCP, .middlePIP, 0.53),
        (.thumbMP, .thumbIP, 0.36),
        (.thumbIP, .thumbTip, 0.33),
    ]

    private func detect(_ buffer: CVPixelBuffer, orientation: CGImagePropertyOrientation) -> (Bool, Bool) {
        let handler = VNImageRequestHandler(cvPixelBuffer: buffer, orientation: orientation, options: [:])
        guard (try? handler.perform([request])) != nil,
              let hand = request.results?.first,
              let points = try? hand.recognizedPoints(.all),
              let thumb = points[.thumbTip], let index = points[.indexTip],
              thumb.confidence > 0.3, index.confidence > 0.3 else {
            return lost()
        }
        misses = 0
        let gapAbs = hypot(thumb.location.x - index.location.x, thumb.location.y - index.location.y)

        // Grandezza della mano: mediana delle stime dalle ossa visibili.
        var estimates: [CGFloat] = []
        for (a, b, ratio) in Self.bones {
            guard let pa = points[a], let pb = points[b], pa.confidence > 0.2, pb.confidence > 0.2 else { continue }
            let length = hypot(pa.location.x - pb.location.x, pa.location.y - pb.location.y)
            if length > 0.003 { estimates.append(length / ratio) }
        }
        let gap: CGFloat
        if !estimates.isEmpty {
            estimates.sort()
            let size = estimates[estimates.count / 2]
            guard size > 0.02 else { return (true, pinching) }
            gap = gapAbs / size
        } else {
            // Nessun osso affidabile: distanza assoluta (coordinate normalizzate dell'immagine),
            // tarata su una mano a ~30 cm (polso–indice ≈ 0,15 dell'immagine).
            gap = gapAbs / 0.15
        }
        pinching = pinching ? gap < 0.5 : gap < 0.3
        return (true, pinching)
    }

    private func lost() -> (Bool, Bool) {
        misses += 1
        if misses <= Self.maxMisses, pinching { return (true, true) }
        pinching = false
        return (false, false)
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
