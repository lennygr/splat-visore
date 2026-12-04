import CoreGraphics
import CoreVideo
import Foundation
import Vision

/// Profondità in metri dalla coppia stereo delle foto spaziali di iPhone.
///
/// 1. Flusso ottico di Vision dall'occhio sinistro al destro (immagini ridotte a 1024 px):
///    lo spostamento orizzontale è la disparità stereo.
/// 2. Dove la disparità è affidabile (≥ 1,5 px, poco spostamento verticale):
///    z = focale × baseline / disparità.
/// 3. Depth Anything (sull'occhio sinistro) viene riportato in metri con i minimi quadrati
///    su 1/z = a·d + b. Così non serve più scegliere "Interno/Misto/Esterno".
enum StereoDepth {
    struct Fit: Sendable {
        let a: Float
        let b: Float
        let samples: Int
    }

    private static let workWidth = 1024

    /// nil se la foto non è spaziale o lo stereo non è affidabile (si torna alla scelta "Ambiente").
    static func fit(photo: SpatialPhoto, disparity: DepthMap) -> Fit? {
        guard let left = photo.left?.image, let right = photo.right?.image,
              let baseline = photo.baselineMeters, baseline > 0.001,
              let leftSmall = resized(left, width: workWidth),
              let rightSmall = resized(right, width: workWidth) else { return nil }

        let request = VNGenerateOpticalFlowRequest(targetedCGImage: rightSmall, options: [:])
        request.computationAccuracy = .high
        request.outputPixelFormat = kCVPixelFormatType_TwoComponent32Float
        let handler = VNImageRequestHandler(cgImage: leftSmall, options: [:])
        guard (try? handler.perform([request])) != nil,
              let flow = request.results?.first?.pixelBuffer else { return nil }

        CVPixelBufferLockBaseAddress(flow, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(flow, .readOnly) }
        let fw = CVPixelBufferGetWidth(flow)
        let fh = CVPixelBufferGetHeight(flow)
        let rowBytes = CVPixelBufferGetBytesPerRow(flow)
        guard let base = CVPixelBufferGetBaseAddress(flow), fw > 8, fh > 8 else { return nil }

        // Unità del flusso: pixel del buffer d'uscita; li riportiamo ai pixel di leftSmall.
        let unit = Float(leftSmall.width) / Float(fw)
        // Focale in pixel di leftSmall.
        let focal = Float(photo.focalLengthPixels) * Float(leftSmall.width) / Float(photo.image.width)

        // Verso atteso dello spostamento: quello della maggioranza dei punti.
        var horizontal: [Float] = []
        var vertical: [Float] = []
        horizontal.reserveCapacity(fw * fh / 4)
        for y in Swift.stride(from: 0, to: fh, by: 2) {
            let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: Float.self)
            for x in Swift.stride(from: 0, to: fw, by: 2) {
                horizontal.append(row[x * 2] * unit)
                vertical.append(row[x * 2 + 1] * unit)
            }
        }
        let sorted = horizontal.sorted()
        guard !sorted.isEmpty else { return nil }
        let sign: Float = sorted[sorted.count / 2] < 0 ? -1 : 1

        var xs: [Float] = []
        var ys: [Float] = []
        var k = 0
        for y in Swift.stride(from: 0, to: fh, by: 2) {
            for x in Swift.stride(from: 0, to: fw, by: 2) {
                defer { k += 1 }
                let dx = horizontal[k] * sign
                guard dx >= 1.5, abs(vertical[k]) < 0.5 * dx else { continue }
                let z = focal * Float(baseline) / dx
                guard z > 0.2, z < 60 else { continue }
                // Disparità di Depth Anything nello stesso punto (coordinate normalizzate).
                let u = min(disparity.width - 1, Int((Float(x) + 0.5) / Float(fw) * Float(disparity.width)))
                let v = min(disparity.height - 1, Int((Float(y) + 0.5) / Float(fh) * Float(disparity.height)))
                let d = disparity.values[v * disparity.width + u]
                guard d.isFinite else { continue }
                xs.append(d)
                ys.append(1 / z)
            }
        }
        guard let line = robustFit(xs, ys) else { return nil }
        return Fit(a: line.a, b: line.b, samples: xs.count)
    }

    /// Minimi quadrati con un giro di scarto dei punti anomali; nil se pochi punti o pendenza ≤ 0.
    static func robustFit(_ xs: [Float], _ ys: [Float]) -> (a: Float, b: Float)? {
        guard var line = leastSquares(xs, ys) else { return nil }
        let residuals = zip(xs, ys).map { $1 - (line.a * $0 + line.b) }
        let sigma = sqrt(residuals.map { $0 * $0 }.reduce(0, +) / Float(max(1, residuals.count)))
        if sigma > 0 {
            let keep = residuals.indices.filter { abs(residuals[$0]) < 2.0 * sigma }
            if let refined = leastSquares(keep.map { xs[$0] }, keep.map { ys[$0] }) { line = refined }
        }
        return line.a > 0 ? line : nil
    }

    private static func leastSquares(_ xs: [Float], _ ys: [Float]) -> (a: Float, b: Float)? {
        guard xs.count >= 200 else { return nil }
        let n = Float(xs.count)
        let mx = xs.reduce(0, +) / n
        let my = ys.reduce(0, +) / n
        var sxx: Float = 0
        var sxy: Float = 0
        for (x, y) in zip(xs, ys) {
            sxx += (x - mx) * (x - mx)
            sxy += (x - mx) * (y - my)
        }
        guard sxx > 1e-12 else { return nil }
        let a = sxy / sxx
        return (a, my - a * mx)
    }

    private static func resized(_ image: CGImage, width: Int) -> CGImage? {
        let scale = Double(width) / Double(image.width)
        let height = max(1, Int((Double(image.height) * scale).rounded()))
        guard let context = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                                      bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
        context.interpolationQuality = .high
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        return context.makeImage()
    }
}
