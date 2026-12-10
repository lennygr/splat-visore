import Foundation
import simd

/// Generatore pseudo-casuale riproducibile (SplitMix64) per RANSAC.
struct SplitMix64: RandomNumberGenerator {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

/// Pavimento nel riferimento della camera della foto (metri, y su, avanti = −z): n·p + d = 0,
/// n verso l'alto, d = altezza della camera sopra il pavimento.
/// Stessa logica di tools/world_test.py (floor_plane).
struct FloorPlane: Codable, Equatable {
    var normal: SIMD3<Float>
    var d: Float

    static let maxTiltDegrees: Float = 35
    static let iterations = 400

    /// Distanza (con segno, positiva sopra) di un punto dal piano.
    func signedDistance(_ p: SIMD3<Float>) -> Float { simd_dot(normal, p) + d }

    /// Tolleranza degli inlier: 1 cm + 2% della profondità.
    static func tolerance(depth: Float) -> Float { 0.01 + 0.02 * abs(depth) }

    /// Rotazione mondo livellato <- camera della foto: la normale del pavimento va su +y.
    var leveling: simd_quatf {
        let up = SIMD3<Float>(0, 1, 0)
        let axis = simd_cross(normal, up)
        let s = simd_length(axis)
        if s < 1e-6 { return simd_quatf(ix: 0, iy: 0, iz: 0, r: 1) }
        return simd_quatf(angle: atan2(s, simd_dot(normal, up)), axis: axis / s)
    }

    /// Punto 3D (metri, camera della foto) del pixel (x, y) della griglia con profondità z.
    @inline(__always)
    static func point(x: Int, y: Int, z: Float, width w: Int, height h: Int, focal: Float) -> SIMD3<Float> {
        SIMD3((Float(x) + 0.5 - Float(w) / 2) / focal * z, -(Float(y) + 0.5 - Float(h) / 2) / focal * z, -z)
    }

    /// RANSAC sui punti 3D del terzo inferiore e oltre dell'immagine: normale entro 35° dall'alto
    /// (la foto è scattata in piedi), camera 0,3–3 m sopra il piano, almeno il 3% di inlier;
    /// poi due giri di minimi quadrati (autovettore minore della covarianza) sugli inlier.
    static func detect(z: [Float], width w: Int, height h: Int, focal: Float, seed: UInt64 = 3) -> FloorPlane? {
        var rng = SplitMix64(seed: seed)
        var candidates: [Int] = []
        candidates.reserveCapacity(w * h / 2)
        for y in (h / 3)..<h {
            for x in 0..<w where z[y * w + x] > 0 { candidates.append(y * w + x) }
        }
        guard candidates.count >= 100 else { return nil }
        let count = min(20_000, candidates.count)
        var sample: [SIMD3<Float>] = []
        sample.reserveCapacity(count)
        for _ in 0..<count {
            let i = candidates[Int(rng.next() % UInt64(candidates.count))]
            sample.append(point(x: i % w, y: i / w, z: z[i], width: w, height: h, focal: focal))
        }
        let up = SIMD3<Float>(0, 1, 0)
        let cosTilt = cos(maxTiltDegrees * .pi / 180)
        var best: FloorPlane?
        var bestCount = 0
        for _ in 0..<iterations {
            let a = sample[Int(rng.next() % UInt64(count))]
            let b = sample[Int(rng.next() % UInt64(count))]
            let c = sample[Int(rng.next() % UInt64(count))]
            var n = simd_cross(b - a, c - a)
            let length = simd_length(n)
            guard length > 1e-9 else { continue }
            n /= length
            if simd_dot(n, up) < 0 { n = -n }
            guard simd_dot(n, up) >= cosTilt else { continue }
            let d = -simd_dot(n, a)
            guard d >= 0.3, d <= 3 else { continue }
            var inliers = 0
            for p in sample where abs(simd_dot(n, p) + d) < tolerance(depth: p.z) { inliers += 1 }
            if inliers > bestCount {
                bestCount = inliers
                best = FloorPlane(normal: n, d: d)
            }
        }
        guard var plane = best, Float(bestCount) >= 0.03 * Float(count) else { return nil }
        for _ in 0..<2 {
            let inliers = sample.filter { abs(plane.signedDistance($0)) < tolerance(depth: $0.z) }
            guard inliers.count >= 3 else { break }
            let centroid = inliers.reduce(SIMD3<Float>.zero, +) / Float(inliers.count)
            var cov = simd_float3x3()
            for p in inliers {
                let q = p - centroid
                cov += simd_float3x3(columns: (q * q.x, q * q.y, q * q.z))
            }
            guard var n = smallestEigenvector(cov) else { break }
            if simd_dot(n, up) < 0 { n = -n }
            plane = FloorPlane(normal: n, d: -simd_dot(n, centroid))
        }
        guard plane.d >= 0.2 else { return nil }
        return plane
    }

    /// Pixel della griglia che stanno sul pavimento.
    func inliers(z: [Float], width w: Int, height h: Int, focal: Float) -> [Bool] {
        var mask = [Bool](repeating: false, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                let zi = z[y * w + x]
                guard zi > 0 else { continue }
                let p = Self.point(x: x, y: y, z: zi, width: w, height: h, focal: focal)
                mask[y * w + x] = abs(signedDistance(p)) < Self.tolerance(depth: zi)
            }
        }
        return mask
    }

    /// Autovettore dell'autovalore minore (matrice simmetrica 3×3): iterazione inversa.
    private static func smallestEigenvector(_ m: simd_float3x3) -> SIMD3<Float>? {
        let trace = m[0, 0] + m[1, 1] + m[2, 2]
        let shifted = m + simd_float3x3(diagonal: SIMD3(repeating: 1e-6 * max(trace, 1e-9)))
        guard abs(shifted.determinant) > 1e-30 else { return nil }
        let inverse = shifted.inverse
        var v = simd_normalize(SIMD3<Float>(0.1, 1, 0.1))
        for _ in 0..<40 {
            let next = inverse * v
            let length = simd_length(next)
            guard length > 0, length.isFinite else { return nil }
            v = next / length
        }
        return v
    }
}

/// Zona percorribile nel mondo livellato (metri, camera della foto all'origine, y su):
/// celle da 0,25 m del pavimento visibile più un margine di 0,5 m, al massimo entro 15 m.
struct WalkZone: Codable {
    static let cellSize: Float = 0.25
    static let margin: Float = 0.5
    static let maxRadius: Float = 15

    var cell: Float = WalkZone.cellSize
    var cells: [SIMD2<Int32>]
    /// Altezza della camera della foto sopra il pavimento (metri).
    var cameraHeight: Float
    /// true se il pavimento non è stato trovato (disco davanti al punto di scatto).
    var fallback: Bool

    private var lookup: Set<SIMD2<Int32>>?

    enum CodingKeys: String, CodingKey { case cell, cells, cameraHeight, fallback }

    init(cells: Set<SIMD2<Int32>>, cameraHeight: Float, fallback: Bool) {
        self.cells = Array(cells)
        self.cameraHeight = cameraHeight
        self.fallback = fallback
        self.lookup = cells
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        cell = try c.decode(Float.self, forKey: .cell)
        cells = try c.decode([SIMD2<Int32>].self, forKey: .cells)
        cameraHeight = try c.decode(Float.self, forKey: .cameraHeight)
        fallback = try c.decode(Bool.self, forKey: .fallback)
        lookup = Set(cells)
    }

    var area: Float { Float(cells.count) * cell * cell }

    func key(_ x: Float, _ z: Float) -> SIMD2<Int32> {
        SIMD2(Int32((x / cell).rounded(.down)), Int32((z / cell).rounded(.down)))
    }

    func contains(x: Float, z: Float) -> Bool {
        (lookup ?? Set(cells)).contains(key(x, z))
    }

    /// Punto della zona più vicino a (x, z) e distanza fuori dalla zona (0 se dentro).
    func nearest(x: Float, z: Float) -> (point: SIMD2<Float>, outside: Float) {
        if contains(x: x, z: z) || cells.isEmpty { return (SIMD2(x, z), 0) }
        var best = SIMD2<Float>(x, z)
        var bestDistance = Float.greatestFiniteMagnitude
        let p = SIMD2<Float>(x, z)
        for c in cells {
            let lo = SIMD2<Float>(Float(c.x), Float(c.y)) * cell
            let q = SIMD2<Float>(min(max(p.x, lo.x), lo.x + cell), min(max(p.y, lo.y), lo.y + cell))
            let distance = simd_distance(p, q)
            if distance < bestDistance {
                bestDistance = distance
                best = q
            }
        }
        return (best, bestDistance)
    }

    /// Zona dalle posizioni (mondo livellato) dei pixel del pavimento; se non ce ne sono,
    /// disco di 2 m di diametro davanti al punto di scatto (da 0 a 2 m in avanti).
    static func make(floorPoints: [SIMD3<Float>], cameraHeight: Float, forward: SIMD2<Float>) -> WalkZone {
        var seen = Set<SIMD2<Int32>>()
        let zone0 = WalkZone(cells: [], cameraHeight: cameraHeight, fallback: false)
        for p in floorPoints { seen.insert(zone0.key(p.x, p.z)) }
        if seen.count < 4 {
            var disc = Set<SIMD2<Int32>>()
            let center = forward * 1
            let r = Int32((1 / cellSize).rounded(.up)) + 1
            let c0 = zone0.key(center.x, center.y)
            for di in -r...r {
                for dk in -r...r {
                    let k = SIMD2(c0.x + di, c0.y + dk)
                    let mid = (SIMD2<Float>(Float(k.x), Float(k.y)) + 0.5) * cellSize
                    if simd_distance(mid, center) <= 1 { disc.insert(k) }
                }
            }
            return WalkZone(cells: disc, cameraHeight: cameraHeight, fallback: true)
        }
        let m = Int32((margin / cellSize).rounded())
        var zone = Set<SIMD2<Int32>>()
        for c in seen {
            for di in -m...m {
                for dk in -m...m where di * di + dk * dk <= m * m {
                    let k = SIMD2(c.x + di, c.y + dk)
                    let mid = (SIMD2<Float>(Float(k.x), Float(k.y)) + 0.5) * cellSize
                    if simd_length(mid) <= maxRadius { zone.insert(k) }
                }
            }
        }
        return WalkZone(cells: zone, cameraHeight: cameraHeight, fallback: false)
    }
}

/// Colore della nebbia: media dei colori della foto schiarita a metà verso il bianco (sRGB 0–1).
enum FogColor {
    static func from(rgba: [UInt8], count: Int) -> SIMD3<Float> {
        guard count > 0 else { return SIMD3(repeating: 0.8) }
        let step = max(1, count / 200_000)
        var sum = SIMD3<Double>.zero
        var n = 0.0
        var i = 0
        while i < count {
            sum += SIMD3(Double(rgba[i * 4]), Double(rgba[i * 4 + 1]), Double(rgba[i * 4 + 2]))
            n += 1
            i += step
        }
        let mean = SIMD3<Float>(Float(sum.x / (n * 255)), Float(sum.y / (n * 255)), Float(sum.z / (n * 255)))
        return 0.5 * mean + SIMD3(repeating: 0.5)
    }

    /// sRGB -> lineare (gamma 2,2, come lo shader di MetalSplatter).
    static func linear(_ c: SIMD3<Float>) -> SIMD3<Float> {
        SIMD3(pow(c.x, 2.2), pow(c.y, 2.2), pow(c.z, 2.2))
    }
}
