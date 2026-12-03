import CoreGraphics
import Foundation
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
/// 2. bordi agganciati al lato più vicino (niente strisciate);
/// 3. un disco per pixel (passo 2), rivolto alla fotocamera che l'ha visto, posato nel mondo ARKit.
/// Doppioni: griglia di voxel a più livelli (lato ≈ impronta del pixel); a parità di cella
/// vince lo scatto precedente. Origine e "avanti" = posa del primo scatto.
enum SceneFusion {
    struct Settings {
        var stride = 2
        var maxSplats = 2_000_000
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

        for (index, frame) in frames.enumerated() {
            progress(index + 1)
            if points.count >= settings.maxSplats { break }
            guard var z = depth(for: frame, model: depthModel, settings: settings) else { continue }
            let w = CapturedFrame.width
            let h = CapturedFrame.height
            DepthSplats.snapEdges(&z, width: w, height: h)
            guard let rgba = pixels(frame.image) else { continue }

            let t = frame.worldFromCamera
            let cameraRotation = simd_quatf(simd_float3x3(columns: (
                SIMD3(t.columns.0.x, t.columns.0.y, t.columns.0.z),
                SIMD3(t.columns.1.x, t.columns.1.y, t.columns.1.z),
                SIMD3(t.columns.2.x, t.columns.2.y, t.columns.2.z))))
            let rotation = simd_normalize(unyaw * cameraRotation)
            var added = 0
            for y in Swift.stride(from: 0, to: h, by: settings.stride) {
                for x in Swift.stride(from: 0, to: w, by: settings.stride) {
                    let depthMeters = z[y * w + x]
                    guard depthMeters >= settings.minDepth, depthMeters <= settings.maxDepth else { continue }
                    // Pixel -> fotocamera ARKit (x destra, y su, avanti = -z) -> mondo.
                    let camera = SIMD4<Float>((Float(x) + 0.5 - frame.cx) / frame.fx * depthMeters,
                                              -(Float(y) + 0.5 - frame.cy) / frame.fy * depthMeters,
                                              -depthMeters, 1)
                    let world4 = t * camera
                    let world = SIMD3(world4.x, world4.y, world4.z)

                    let footprint = Float(settings.stride) * depthMeters / frame.fx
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

    /// Profondità in metri sulla griglia 518×392 (0 = non valida).
    private static func depth(for frame: CapturedFrame, model: DepthModel?, settings: Settings) -> [Float]? {
        let w = CapturedFrame.width
        let h = CapturedFrame.height
        if let model, let lidar = frame.lidar, let confidence = frame.confidence,
           let disparity = try? model.predict(frame.image),
           disparity.width == w, disparity.height == h,
           let fit = fitInverseDepth(disparity: disparity, lidar: lidar, confidence: confidence,
                                     lidarWidth: frame.lidarWidth, lidarHeight: frame.lidarHeight) {
            var z = [Float](repeating: 0, count: w * h)
            for i in 0..<(w * h) {
                let inverse = fit.a * disparity.values[i] + fit.b
                if inverse > 1 / settings.maxDepth { z[i] = 1 / inverse }
            }
            return z
        }
        // Ripiego: solo LiDAR affidabile, ingrandito alla griglia.
        guard let lidar = frame.lidar, frame.lidarWidth > 0 else { return nil }
        var z = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                let lx = min(frame.lidarWidth - 1, x * frame.lidarWidth / w)
                let ly = min(frame.lidarHeight - 1, y * frame.lidarHeight / h)
                let k = ly * frame.lidarWidth + lx
                if let confidence = frame.confidence, confidence[k] < 2 { continue }
                z[y * w + x] = lidar[k]
            }
        }
        return z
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
