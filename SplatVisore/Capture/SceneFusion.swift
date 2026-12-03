import CoreGraphics
import Foundation
import ImageIO
import Metal
import MetalSplatter
import simd
import SplatIO

/// Unisce gli scatti della cattura ambiente in un'unica scena di gaussiane.
///
/// Per ogni scatto:
/// 1. profondità densa: Depth Anything (dettagli, 518×392) riportata in metri con il LiDAR
///    (minimi quadrati su 1/z = a·disparità + b, con un giro di scarto dei punti anomali);
///    senza un buon allineamento si usa solo il LiDAR dove è affidabile;
/// 2. bordi agganciati al lato più vicino (niente strisciate), poi ingrandimento a 1036×784
///    che sui bordi non mescola primo piano e sfondo;
/// 3. un disco per pixel, rivolto alla fotocamera che l'ha visto, posato nel mondo ARKit.
///    Il passo tra i pixel si adatta al numero di scatti per restare sotto `maxSplats`.
/// Doppioni: griglia di voxel a più livelli (lato ≈ impronta del pixel); a parità di cella
/// vince lo scatto precedente. Origine e "avanti" = posa del primo scatto.
enum SceneFusion {
    struct Settings {
        var maxSplats = 4_000_000
        var worldScale: Float = 10
        var minDepth: Float = 0.15
        var maxDepth: Float = 40
    }

    struct Result {
        let buffer: MetalBuffer<EncodedSplatPoint>
        let usedFrames: Int
    }

    enum FusionError: LocalizedError {
        case empty
        var errorDescription: String? {
            "Nessuno scatto utilizzabile: serve il LiDAR e un ambiente illuminato, entro qualche metro."
        }
    }

    static func fuse(frames: [CapturedFrame],
                     depthModel: DepthModel?,
                     settings: Settings,
                     device: MTLDevice,
                     progress: @escaping @Sendable (Int) -> Void) throws -> Result {
        guard let first = frames.first else { throw FusionError.empty }
        let s = settings.worldScale
        let origin = SIMD3(first.worldFromCamera.columns.3.x, first.worldFromCamera.columns.3.y,
                           first.worldFromCamera.columns.3.z)
        let firstForward = -SIMD3(first.worldFromCamera.columns.2.x, first.worldFromCamera.columns.2.y,
                                  first.worldFromCamera.columns.2.z)
        let unyaw = simd_quatf(angle: -atan2(-firstForward.x, -firstForward.z), axis: SIMD3(0, 1, 0))

        let shC0 = SplatPoint.Color.SH_C0
        let baseVoxel: Float = 0.002
        var occupied = Set<SIMD4<Int32>>()
        var points: [EncodedSplatPoint] = []
        points.reserveCapacity(min(settings.maxSplats, frames.count * 30_000))
        var used = 0
        let w = CapturedFrame.width
        let h = CapturedFrame.height
        // Circa 2,5 volte il budget per scatto: i doppioni tra scatti vicini vengono scartati.
        let perFrame = Float(settings.maxSplats) * 2.5 / Float(frames.count)
        let step = min(4, max(1, Int(ceil(sqrt(Float(w * h) / perFrame)))))

        for (index, frame) in frames.enumerated() {
            progress(index + 1)
            if points.count >= settings.maxSplats { break }
            guard let image = decode(frame.jpeg), let rgba = pixels(image),
                  let z = depth(for: frame, image: image, model: depthModel, settings: settings) else { continue }

            let t = frame.worldFromCamera
            let cameraRotation = simd_quatf(simd_float3x3(columns: (
                SIMD3(t.columns.0.x, t.columns.0.y, t.columns.0.z),
                SIMD3(t.columns.1.x, t.columns.1.y, t.columns.1.z),
                SIMD3(t.columns.2.x, t.columns.2.y, t.columns.2.z))))
            let rotation = simd_normalize(unyaw * cameraRotation)
            var added = 0
            for y in Swift.stride(from: 0, to: h, by: step) {
                for x in Swift.stride(from: 0, to: w, by: step) {
                    let depthMeters = z[y * w + x]
                    guard depthMeters >= settings.minDepth, depthMeters <= settings.maxDepth else { continue }
                    // Pixel -> fotocamera ARKit (x destra, y su, avanti = -z) -> mondo.
                    let camera = SIMD4<Float>((Float(x) + 0.5 - frame.cx) / frame.fx * depthMeters,
                                              -(Float(y) + 0.5 - frame.cy) / frame.fy * depthMeters,
                                              -depthMeters, 1)
                    let world4 = t * camera
                    let world = SIMD3(world4.x, world4.y, world4.z)

                    let footprint = Float(step) * depthMeters / frame.fx
                    let level = max(0, Int(ceil(log2(max(footprint, baseVoxel) / baseVoxel))))
                    let voxel = baseVoxel * Float(1 << level)
                    let key = SIMD4<Int32>(Int32(level),
                                           Int32(floor(world.x / voxel)),
                                           Int32(floor(world.y / voxel)),
                                           Int32(floor(world.z / voxel)))
                    guard occupied.insert(key).inserted else { continue }

                    let i = (y * w + x) * 4
                    let color = SIMD3<Float>(Float(rgba[i]), Float(rgba[i + 1]), Float(rgba[i + 2])) / 255
                    let radius = 0.7 * footprint * s
                    points.append(EncodedSplatPoint(position: unyaw.act(world - origin) * s,
                                                    colorSH0: (color - 0.5) / shC0,
                                                    opacity: 0.98,
                                                    scale: SIMD3(radius, radius, radius * 0.3),
                                                    rotation: rotation))
                    added += 1
                    if points.count >= settings.maxSplats { break }
                }
                if points.count >= settings.maxSplats { break }
            }
            if added > 0 { used += 1 }
        }

        guard !points.isEmpty else { throw FusionError.empty }
        let buffer = try MetalBuffer<EncodedSplatPoint>(device: device, capacity: points.count)
        for (i, point) in points.enumerated() {
            buffer.values[i] = point
        }
        buffer.count = points.count
        return Result(buffer: buffer, usedFrames: used)
    }

    /// Profondità in metri sulla griglia 1036×784 (0 = non valida): calcolata a 518×392,
    /// bordi agganciati, poi ingrandita.
    private static func depth(for frame: CapturedFrame, image: CGImage, model: DepthModel?,
                              settings: Settings) -> [Float]? {
        let lw = CapturedFrame.width / 2
        let lh = CapturedFrame.height / 2
        var low = [Float](repeating: 0, count: lw * lh)
        if let model, let lidar = frame.lidar, let confidence = frame.confidence,
           let disparity = try? model.predict(image),
           disparity.width == lw, disparity.height == lh,
           let fit = fitInverseDepth(disparity: disparity, lidar: lidar, confidence: confidence,
                                     lidarWidth: frame.lidarWidth, lidarHeight: frame.lidarHeight) {
            for i in 0..<(lw * lh) {
                let inverse = fit.a * disparity.values[i] + fit.b
                if inverse > 1 / settings.maxDepth { low[i] = 1 / inverse }
            }
        } else {
            // Ripiego: solo LiDAR affidabile.
            guard let lidar = frame.lidar, frame.lidarWidth > 0 else { return nil }
            for y in 0..<lh {
                for x in 0..<lw {
                    let k = min(frame.lidarHeight - 1, y * frame.lidarHeight / lh) * frame.lidarWidth
                        + min(frame.lidarWidth - 1, x * frame.lidarWidth / lw)
                    if let confidence = frame.confidence, confidence[k] < 2 { continue }
                    low[y * lw + x] = lidar[k]
                }
            }
        }
        DepthSplats.snapEdges(&low, width: lw, height: lh)
        return upsample(low, width: lw, height: lh, to: CapturedFrame.width, CapturedFrame.height)
    }

    /// Ingrandimento bilineare, ma dove i 4 vicini differiscono più del 10% (bordo) o uno non è
    /// valido si prende il più vicino: così primo piano e sfondo non si mescolano.
    private static func upsample(_ low: [Float], width lw: Int, height lh: Int, to w: Int, _ h: Int) -> [Float] {
        var z = [Float](repeating: 0, count: w * h)
        let sx = Float(lw) / Float(w)
        let sy = Float(lh) / Float(h)
        for y in 0..<h {
            let fy = min(max((Float(y) + 0.5) * sy - 0.5, 0), Float(lh - 1))
            let y0 = Int(fy)
            let y1 = min(y0 + 1, lh - 1)
            let ty = fy - Float(y0)
            for x in 0..<w {
                let fx = min(max((Float(x) + 0.5) * sx - 0.5, 0), Float(lw - 1))
                let x0 = Int(fx)
                let x1 = min(x0 + 1, lw - 1)
                let tx = fx - Float(x0)
                let a = low[y0 * lw + x0], b = low[y0 * lw + x1]
                let c = low[y1 * lw + x0], d = low[y1 * lw + x1]
                let lo = min(min(a, b), min(c, d))
                let hi = max(max(a, b), max(c, d))
                if lo > 0, hi - lo <= 0.1 * lo {
                    z[y * w + x] = (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty
                } else {
                    let nx = tx < 0.5 ? x0 : x1
                    let ny = ty < 0.5 ? y0 : y1
                    z[y * w + x] = low[ny * lw + nx]
                }
            }
        }
        return z
    }

    private static func decode(_ data: Data) -> CGImage? {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        return CGImageSourceCreateImageAtIndex(source, 0, nil)
    }

    /// 1/z ≈ a·d + b sui punti LiDAR affidabili (0,2–5 m); nil se pochi punti o a ≤ 0.
    private static func fitInverseDepth(disparity: DepthMap, lidar: [Float], confidence: [UInt8],
                                        lidarWidth lw: Int, lidarHeight lh: Int) -> (a: Float, b: Float)? {
        var xs: [Float] = []
        var ys: [Float] = []
        for j in Swift.stride(from: 0, to: lh, by: 2) {
            for i in Swift.stride(from: 0, to: lw, by: 2) {
                let k = j * lw + i
                let meters = lidar[k]
                guard confidence[k] >= 2, meters > 0.2, meters < 5 else { continue }
                let u = min(disparity.width - 1, Int((Float(i) + 0.5) * Float(disparity.width) / Float(lw)))
                let v = min(disparity.height - 1, Int((Float(j) + 0.5) * Float(disparity.height) / Float(lh)))
                let d = disparity.values[v * disparity.width + u]
                guard d.isFinite else { continue }
                xs.append(d)
                ys.append(1 / meters)
            }
        }
        guard var line = leastSquares(xs, ys) else { return nil }
        // Un giro di scarto dei punti anomali (oltre 2,5 deviazioni standard).
        let residuals = zip(xs, ys).map { $1 - (line.a * $0 + line.b) }
        let sigma = sqrt(residuals.map { $0 * $0 }.reduce(0, +) / Float(residuals.count))
        if sigma > 0 {
            let keep = residuals.indices.filter { abs(residuals[$0]) < 2.5 * sigma }
            if let refined = leastSquares(keep.map { xs[$0] }, keep.map { ys[$0] }) { line = refined }
        }
        return line.a > 0 ? line : nil
    }

    private static func leastSquares(_ xs: [Float], _ ys: [Float]) -> (a: Float, b: Float)? {
        guard xs.count >= 100 else { return nil }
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

    private static func pixels(_ image: CGImage) -> [UInt8]? {
        let w = CapturedFrame.width
        let h = CapturedFrame.height
        var data = [UInt8](repeating: 0, count: w * h * 4)
        let ok = data.withUnsafeMutableBytes { raw -> Bool in
            guard let context = CGContext(data: raw.baseAddress, width: w, height: h, bitsPerComponent: 8,
                                          bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        return ok ? data : nil
    }
}
