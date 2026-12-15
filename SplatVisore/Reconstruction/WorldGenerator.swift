import CoreGraphics
import Foundation
import MetalSplatter
import simd
import SplatIO
import Vision

/// v17 "Genera mondo": da una foto 3D un mondo a 360°, prima il panorama e poi il 3D (idea di PanoDreamer,
/// reimplementata da zero). Stessa logica, nomi e parametri di tools/genworld_test.py:
/// 0. foto 3D (già fatta) livellata: pavimento, altrimenti rollio da VNDetectHorizonRequest e beccheggio dal
///    confine del cielo; la foto va nel panorama equirettangolare alla sua posizione;
/// 1. panorama colore 3072×1536: tasselli prospettici 512×512 (FOV 60°) nell'ordine di `tilePlan`, ognuno
///    riempito da Moebius (pasteBack, seme = seme del mondo + indice), guadagno e offset per canale
///    sull'anello noto, riproiezione dei soli ignoti (più la fascia della maschera) con peso dal centro;
/// 2. panorama profondità: Depth Anything sugli stessi tasselli (due fasce 512×384), agganciato in disparità
///    ai pixel noti (robustAffine della v14), chiusura del giro con offset a sinistra e a destra;
///    cielo e oltre `farThreshold` -> strato lontano a 360°;
/// 3. splat: la foto tiene i suoi splat, il resto del panorama diventa dischi dal centro (v16), "generati";
/// 4. camminata: WorldBuilder sulla scena a 360° (WorldBuilder.preparePanorama).
/// Lavoro a passi in Documents/Generati/lavoro: salvataggio dopo ogni tassello.
final class WorldGenerator: @unchecked Sendable {
    // Parametri (tools/genworld_test.py)
    static let panoWidth = 3072
    static let panoHeight = 1536
    static let tileSize = 512
    static let tileFov: Float = 60
    static let minTileKnown: Float = 0.40
    static let maxSplit = 3
    static let maskGrow = 3
    static let centerFloor: Float = 0.1
    static let farCell = 2
    static let farRadius: Float = DepthSplats.extRadius
    static let walkYaws: [Float] = [0, 60, 120, 180, 240, 300]
    static let closeGap: Float = 15
    static let moebiusSeconds: Double = 10
    static let maxGenerated = 3_000_000
    static let discRadius: Float = 0.6
    static let maxResidual: Float = 0.08
    static let minKnown = 200
    static let minRing = 40
    static let farMark: Float = 1e4

    /// "Quanto in giro".
    enum Roam: String, CaseIterable, Identifiable, Codable {
        case look, steps, walk

        var id: String { rawValue }

        var label: String {
            switch self {
            case .look: return "Guardarmi attorno"
            case .steps: return "Qualche passo"
            case .walk: return "Camminare"
            }
        }

        var hint: String {
            switch self {
            case .look: return "Solo guardarsi attorno dal punto di scatto: niente camminata."
            case .steps: return "Qualche passo attorno al punto di scatto (fino a 1,5 m)."
            case .walk: return "Tutta la zona percorribile (Interno: la stanza; Esterno 10 m; Paesaggio 5 m)."
            }
        }

        /// Raggio della zona (metri); nil = zona intera.
        func radius(_ scene: DepthSplats.Scene) -> Float? {
            switch self {
            case .look: return 0
            case .steps: return 1.5
            case .walk:
                switch scene {
                case .indoor: return nil
                case .mixed, .outdoor: return 10
                case .landscape: return 5
                }
            }
        }

        var maxViews: Int { self == .walk ? 120 : 60 }

        /// Chiamate a Moebius stimate per la camminata (prove: 10 in una stanza, 52 all'esterno).
        var walkCalls: Int {
            switch self {
            case .look: return 0
            case .steps: return 30
            case .walk: return 80
            }
        }
    }

    struct Tile: Codable {
        var yaw: Float
        var pitch: Float
        var known: Float
    }

    struct State: Codable {
        var photoID: UUID
        var photoName: String
        var seed: UInt64
        var roam: String
        var variant: String
        var highlight: Bool
        var worldScale: Float
        var viewStep: Float
        var sceneKind: String
        var fogColor: [Float]
        /// Mondo livellato <- camera della foto (quaternione: ix, iy, iz, r).
        var leveling: SIMD4<Float>
        var levelSource: String
        /// Altezza della camera sopra il pavimento (dal pavimento della foto), se trovato.
        var cameraHeight: Float?
        /// "color", "depth", "splats".
        var stage = "color"
        var planNext = 0
        var order: [Tile] = []
        var done: [SIMD2<Float>] = []
        var depthNext = 0
        var colorCalls = 0
        var splits = 0
        var colorSeconds: Double = 0
        var depthSeconds: Double = 0
        var fits: [Float] = []
        var closingPairs = 0
        var peakMB = 0
        var notes: [String] = []
        var stoppedEarly = false
        var created = Date()

        var levelingQuat: simd_quatf { simd_quatf(vector: leveling) }
        var roamValue: Roam { Roam(rawValue: roam) ?? .steps }
        var scene: DepthSplats.Scene { DepthSplats.Scene(rawValue: sceneKind) ?? .indoor }
    }

    enum Phase {
        case panorama, depth, splats, save
    }

    struct Progress {
        var phase: Phase
        var index: Int
        var total: Int
        var preview: CGImage?
    }

    struct Result {
        var scene: SavedScene
        var walk: WorldBuilder.State?
        var summary: String
    }

    enum GenerateError: LocalizedError {
        case noBasis
        case cancelled
        var errorDescription: String? {
            switch self {
            case .noBasis: return "Questa foto 3D non ha i dati per Genera mondo: rifai la foto 3D con la v17."
            case .cancelled: return "Annullato."
            }
        }
    }

    // MARK: - Cartella del lavoro in corso

    static var folder: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let url = docs.appendingPathComponent("Generati/lavoro", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private static func file(_ name: String) -> URL { folder.appendingPathComponent(name) }
    private static var stateURL: URL { file("state.json") }

    static func pending() -> State? {
        guard let data = try? Data(contentsOf: stateURL) else { return nil }
        return try? JSONDecoder().decode(State.self, from: data)
    }

    static func discardPending() {
        try? FileManager.default.removeItem(at: folder)
    }

    private static func save(_ state: State) {
        try? JSONEncoder().encode(state).write(to: stateURL, options: .atomic)
    }

    static func start(_ state: State) {
        discardPending()
        save(state)
    }

    /// Ordine dei tasselli (yaw, pitch in gradi): orizzonte ±30…±150 alternando destra e sinistra, poi 180
    /// (chiude il giro); anello a +45° ogni 45° e zenit; anello a −45° e nadir.
    static func tilePlan() -> [SIMD2<Float>] {
        var plan: [SIMD2<Float>] = []
        for k in 1...5 {
            plan.append(SIMD2(-30 * Float(k), 0))
            plan.append(SIMD2(30 * Float(k), 0))
        }
        plan.append(SIMD2(180, 0))
        for pitch: Float in [45, -45] {
            for yaw: Float in [0, -45, 45, -90, 90, -135, 135, 180] { plan.append(SIMD2(yaw, pitch)) }
            plan.append(SIMD2(0, pitch > 0 ? 90 : -90))
        }
        return plan
    }

    static func isClosing(_ yaw: Float) -> Bool { abs(abs(yaw) - 180) < 1e-3 }
    static func isPole(_ pitch: Float) -> Bool { abs(pitch) > 89 }

    /// Stima: chiamate a Moebius (panorama + camminata) e secondi (ultima misura, 10 s la prima volta).
    static func estimate(roam: Roam) -> (calls: Int, seconds: Double) {
        let calls = tilePlan().count + 2 + roam.walkCalls
        let measured = UserDefaults.standard.double(forKey: "gen.moebiusSeconds")
        return (calls, Double(calls) * (measured > 0 ? measured : moebiusSeconds))
    }

    // MARK: - Preparazione (livellamento)

    static func prepare(photo: SavedScene, seed: UInt64, roam: Roam, variant: String, highlight: Bool,
                        worldScale: Float, viewStep: Float) throws -> State {
        guard let basis = SceneStore.loadBasis(photo.id),
              let rgba = SceneStore.loadColors(photo.id, count: basis.info.width * basis.info.height)
        else { throw GenerateError.noBasis }
        let info = basis.info
        let level = leveling(info: info, depth: basis.depth, rgba: rgba)
        let axis = level.quat.act(SIMD3<Float>(0, 0, -1))
        let photoDir = SIMD2<Float>(atan2(-axis.x, -axis.z) * 180 / .pi, asin(min(max(axis.y, -1), 1)) * 180 / .pi)
        return State(photoID: photo.id, photoName: photo.name, seed: seed, roam: roam.rawValue, variant: variant,
                     highlight: highlight, worldScale: worldScale, viewStep: viewStep, sceneKind: info.scene,
                     fogColor: info.fogColor, leveling: level.quat.vector, levelSource: level.source,
                     cameraHeight: info.floor?.d, done: [photoDir])
    }

    /// Mondo livellato <- camera: pavimento (normale su +y, poi avanti della foto a yaw 0); altrimenti
    /// rollio dall'orizzonte di Vision e beccheggio dal confine del cielo (±15°); se mancano, 0.
    static func leveling(info: BasisInfo, depth: [Float], rgba: [UInt8]) -> (quat: simd_quatf, source: String) {
        let w = info.width, h = info.height, f = info.focal
        if let floor = info.floor {
            let q = floor.leveling
            let fw = q.act(SIMD3<Float>(0, 0, -1))
            let fix = simd_quatf(angle: -atan2(-fw.x, -fw.z), axis: SIMD3(0, 1, 0))
            return (fix * q, "pavimento")
        }
        var roll: Float = 0
        var parts: [String] = []
        if let image = makeImage(rgba: rgba, width: w, height: h) {
            let request = VNDetectHorizonRequest()
            if (try? VNImageRequestHandler(cgImage: image, options: [:]).perform([request])) != nil,
               let horizon = request.results?.first {
                roll = -Float(horizon.angle)
                parts.append(String(format: "rollio %.1f° dall'orizzonte", roll * 180 / .pi))
            }
        }
        // Confine del cielo: prima riga non lontana sotto i pixel lontani del bordo alto.
        var rows: [Float] = []
        for x in 0..<w where depth[x] == 0 {
            var y = 0
            while y < h && depth[y * w + x] == 0 { y += 1 }
            if y < h { rows.append(Float(y)) }
        }
        var pitch: Float = 0
        if rows.count >= w / 10 {
            rows.sort()
            let row = rows[Int(Float(rows.count - 1) * 0.9)]
            pitch = min(max(atan((row + 0.5 - Float(h) / 2) / f), -15 * .pi / 180), 15 * .pi / 180)
            parts.append(String(format: "beccheggio %.1f° dal confine del cielo", pitch * 180 / .pi))
        }
        let q = simd_quatf(angle: pitch, axis: SIMD3(1, 0, 0)) * simd_quatf(angle: roll, axis: SIMD3(0, 0, 1))
        return (q, parts.isEmpty ? "nessun riferimento (0°)" : parts.joined(separator: ", "))
    }

    static func makeImage(rgba: [UInt8], width: Int, height: Int) -> CGImage? {
        var data = rgba
        return data.withUnsafeMutableBytes { raw -> CGImage? in
            guard let context = CGContext(data: raw.baseAddress, width: width, height: height, bitsPerComponent: 8,
                                          bytesPerRow: width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
            return context.makeImage()
        }
    }

    // MARK: - Dati in memoria

    private(set) var state: State
    private let W = WorldGenerator.panoWidth
    private let H = WorldGenerator.panoHeight
    private let n = WorldGenerator.tileSize
    private let tf: Float
    private let photoW: Int
    private let photoH: Int
    private let photoF: Float
    private let photoDepth: [Float]
    private let photoRGBA: [UInt8]
    private let skyInverse: Float
    private let level: simd_quatf
    private let colSin: [Float]
    private let colCos: [Float]
    private let rowSin: [Float]
    private let rowCos: [Float]
    private let centerW: [Float]
    /// Inquadratura della foto nel panorama, raggio della foto (0 = lontano o fuori), lontano della foto.
    private var frame: [Bool] = []
    private var rPhoto: [Float] = []
    private var farPhoto: [Bool] = []
    /// Panorama colore (RGB 0–1) e pesi (inf = foto).
    private var color: [Float] = []
    private var weight: [Float] = []
    /// Panorama profondità: disparità radiale, pesi, voti per il lontano.
    private var disp: [Float] = []
    private var dweight: [Float] = []
    private var farW: [Float] = []

    private var moebius: MoebiusInpainter?
    private var depthModel: DepthModel?

    init(state: State) throws {
        guard let basis = SceneStore.loadBasis(state.photoID),
              let rgba = SceneStore.loadColors(state.photoID, count: basis.info.width * basis.info.height)
        else { throw GenerateError.noBasis }
        self.state = state
        photoW = basis.info.width
        photoH = basis.info.height
        photoF = basis.info.focal
        photoDepth = basis.depth
        photoRGBA = rgba
        let range = state.scene.range
        skyInverse = basis.info.skyInverse ?? (1 / range.far + DepthSplats.skyDisparity * (1 / range.near - 1 / range.far))
        level = state.levelingQuat
        tf = Float(WorldGenerator.tileSize) / 2 / tan(WorldGenerator.tileFov * .pi / 360)
        let w = WorldGenerator.panoWidth, h = WorldGenerator.panoHeight
        colSin = (0..<w).map { sin((0.5 - (Float($0) + 0.5) / Float(w)) * 2 * .pi) }
        colCos = (0..<w).map { cos((0.5 - (Float($0) + 0.5) / Float(w)) * 2 * .pi) }
        rowSin = (0..<h).map { sin((0.5 - (Float($0) + 0.5) / Float(h)) * .pi) }
        rowCos = (0..<h).map { cos((0.5 - (Float($0) + 0.5) / Float(h)) * .pi) }
        let size = WorldGenerator.tileSize
        var cw = [Float](repeating: 0, count: size * size)
        for y in 0..<size {
            for x in 0..<size {
                let r = max(abs(Float(x) + 0.5 - Float(size) / 2), abs(Float(y) + 0.5 - Float(size) / 2)) / (Float(size) / 2)
                cw[y * size + x] = 1 - (1 - WorldGenerator.centerFloor) * r * r
            }
        }
        centerW = cw
        photoToPano()
        loadWork()
    }

    // MARK: Geometria del panorama

    @inline(__always) private func panoDirection(_ x: Int, _ y: Int) -> SIMD3<Float> {
        SIMD3(-colSin[x] * rowCos[y], rowSin[y], -colCos[x] * rowCos[y])
    }

    @inline(__always) private func panoCoords(_ d: SIMD3<Float>) -> SIMD2<Float> {
        let u = simd_normalize(d)
        let yaw = atan2(-u.x, -u.z)
        let pitch = asin(min(max(u.y, -1), 1))
        return SIMD2((0.5 - yaw / (2 * .pi)) * Float(W) - 0.5, (0.5 - pitch / .pi) * Float(H) - 0.5)
    }

    @inline(__always) private func panoIndex(_ d: SIMD3<Float>) -> Int {
        let c = panoCoords(d)
        let x = ((Int(c.x.rounded()) % W) + W) % W
        let y = min(max(Int(c.y.rounded()), 0), H - 1)
        return y * W + x
    }

    /// Quattro vicini (giro in x) e pesi bilineari.
    @inline(__always) private func corners(_ c: SIMD2<Float>) -> (SIMD4<Int32>, SIMD4<Float>) {
        let fx = c.x.rounded(.down), fy = c.y.rounded(.down)
        let tx = c.x - fx, ty = c.y - fy
        let x0 = ((Int(fx) % W) + W) % W, x1 = (x0 + 1) % W
        let y0 = min(max(Int(fy), 0), H - 1), y1 = min(max(Int(fy) + 1, 0), H - 1)
        return (SIMD4(Int32(y0 * W + x0), Int32(y0 * W + x1), Int32(y1 * W + x0), Int32(y1 * W + x1)),
                SIMD4((1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty))
    }

    /// Mondo livellato <- tassello (yaw positivo = a sinistra).
    private static func tileRotation(yaw: Float, pitch: Float) -> simd_float3x3 {
        simd_float3x3(simd_quatf(angle: yaw * .pi / 180, axis: SIMD3(0, 1, 0)) * simd_quatf(angle: pitch * .pi / 180, axis: SIMD3(1, 0, 0)))
    }

    @inline(__always) private func tileRay(_ R: simd_float3x3, _ x: Int, _ y: Int) -> SIMD3<Float> {
        R * SIMD3((Float(x) + 0.5 - Float(n) / 2) / tf, -(Float(y) + 0.5 - Float(n) / 2) / tf, -1)
    }

    /// Valore (canali `channels`) del panorama nei pixel del tassello: bilineare sui soli vicini validi;
    /// `all` = tutti e 4 i vicini validi.
    private func panoInTile(_ values: [Float], channels: Int, valid: (Int) -> Bool, R: simd_float3x3) -> (values: [Float], all: [Bool]) {
        var out = [Float](repeating: 0, count: n * n * channels)
        var all = [Bool](repeating: false, count: n * n)
        for y in 0..<n {
            for x in 0..<n {
                let (idx, wt) = corners(panoCoords(tileRay(R, x, y)))
                var sum = [Float](repeating: 0, count: channels)
                var wsum: Float = 0
                var every = true
                for k in 0..<4 {
                    let p = Int(idx[k])
                    if valid(p) {
                        wsum += wt[k]
                        for c in 0..<channels { sum[c] += wt[k] * values[p * channels + c] }
                    } else if wt[k] > 1e-6 {
                        every = false
                    }
                }
                let i = y * n + x
                all[i] = every
                if wsum > 0 { for c in 0..<channels { out[i * channels + c] = sum[c] / wsum } }
            }
        }
        return (out, all)
    }

    /// Pixel del panorama dentro il tassello: indice e coordinate (u, v) nel tassello.
    private func tileFootprint(_ R: simd_float3x3, _ body: (Int, Float, Float) -> Void) {
        let axis = R * SIMD3<Float>(0, 0, -1)
        let pitch = asin(min(max(axis.y, -1), 1))
        let margin: Float = 42 * .pi / 180
        let top: Float = min(pitch + margin, Float.pi / 2)
        let bottom: Float = max(pitch - margin, -Float.pi / 2)
        let fTop: Float = (0.5 - top / Float.pi) * Float(H)
        let fBottom: Float = (0.5 - bottom / Float.pi) * Float(H)
        let yTop = max(0, Int(fTop.rounded(.down)) - 1)
        let yBottom = min(H - 1, Int(fBottom.rounded(.up)) + 1)
        let cosMax = cos(margin)
        let Rt = R.transpose
        let half = Float(n) / 2
        for y in yTop...yBottom {
            for x in 0..<W {
                let d = panoDirection(x, y)
                guard simd_dot(d, axis) > cosMax else { continue }
                let dl = Rt * d
                let zc = -dl.z
                guard zc > 1e-3 else { continue }
                let u = tf * dl.x / zc + half
                let v = -tf * dl.y / zc + half
                guard u >= 0, u < Float(n), v >= 0, v < Float(n) else { continue }
                body(y * W + x, u, v)
            }
        }
    }

    /// Bilineare nel tassello (canali `channels`).
    @inline(__always) private func bilinear(_ img: [Float], channels: Int, _ u: Float, _ v: Float, _ c: Int) -> Float {
        let fx = min(max(u - 0.5, 0), Float(n - 1)), fy = min(max(v - 0.5, 0), Float(n - 1))
        let x0 = Int(fx), y0 = Int(fy), x1 = min(x0 + 1, n - 1), y1 = min(y0 + 1, n - 1)
        let tx = fx - Float(x0), ty = fy - Float(y0)
        let a = img[(y0 * n + x0) * channels + c], b = img[(y0 * n + x1) * channels + c]
        let e = img[(y1 * n + x0) * channels + c], g = img[(y1 * n + x1) * channels + c]
        return (a * (1 - tx) + b * tx) * (1 - ty) + (e * (1 - tx) + g * tx) * ty
    }

    /// Dentro la maschera allargata: distanza (scacchiera) dal bordo esterno / (maskGrow + 1), al massimo 1.
    private func maskRamp(_ mask: [Bool]) -> [Float] {
        var dist = [Int32](repeating: Int32.max, count: n * n)
        var queue: [Int] = []
        for i in 0..<(n * n) where !mask[i] { dist[i] = 0; queue.append(i) }
        var head = 0
        while head < queue.count {
            let p = queue[head]
            head += 1
            let px = p % n, py = p / n
            for dy in -1...1 {
                for dx in -1...1 where dx != 0 || dy != 0 {
                    let xx = px + dx, yy = py + dy
                    guard xx >= 0, xx < n, yy >= 0, yy < n else { continue }
                    let q = yy * n + xx
                    if dist[q] == Int32.max { dist[q] = dist[p] + 1; queue.append(q) }
                }
            }
        }
        return dist.map { min(Float($0) / Float(Self.maskGrow + 1), 1) }
    }

    /// Scritture di un tassello nel panorama: ignoti dentro la maschera (peso del centro) e fascia della
    /// maschera su pixel già riempiti (peso del centro × rampa); mai la foto; oltre |yaw| 165° solo il
    /// tassello di chiusura e i poli.
    private func tileWrites(R: simd_float3x3, yaw: Float, pitch: Float, mask: [Bool],
                            unknown: (Int) -> Bool) -> [(Int, Float, Float, Float)] {
        let ramp = maskRamp(mask)
        let limited = !Self.isClosing(yaw) && !Self.isPole(pitch)
        let maxYaw = (180 - Self.closeGap) * .pi / 180
        var out: [(Int, Float, Float, Float)] = []
        tileFootprint(R) { idx, u, v in
            guard !frame[idx] else { return }
            if limited {
                let x = idx % W
                let panoYaw = (0.5 - (Float(x) + 0.5) / Float(W)) * 2 * .pi
                guard abs(panoYaw) <= maxYaw else { return }
            }
            let ti = min(Int(v), n - 1) * n + min(Int(u), n - 1)
            guard mask[ti] else { return }
            let w = unknown(idx) ? centerW[ti] : centerW[ti] * ramp[ti]
            if w > 0 { out.append((idx, w, u, v)) }
        }
        return out
    }

    // MARK: Fase 0: foto -> panorama

    private func photoToPano() {
        let N = W * H
        frame = [Bool](repeating: false, count: N)
        rPhoto = [Float](repeating: 0, count: N)
        farPhoto = [Bool](repeating: false, count: N)
        color = [Float](repeating: 0, count: N * 3)
        weight = [Float](repeating: 0, count: N)
        let toCamera = simd_float3x3(level.inverse)
        let half = SIMD2<Float>(Float(photoW) / 2, Float(photoH) / 2)
        // Inquadratura e profondità: pixel della foto più vicino al centro del pixel del panorama.
        for y in 0..<H {
            for x in 0..<W {
                let dc = toCamera * panoDirection(x, y)
                let zc = -dc.z
                guard zc > 1e-3 else { continue }
                let u = photoF * dc.x / zc + half.x
                let v = -photoF * dc.y / zc + half.y
                guard u >= 0, u < Float(photoW), v >= 0, v < Float(photoH) else { continue }
                let i = y * W + x
                frame[i] = true
                let zp = photoDepth[Int(v) * photoW + Int(u)]
                if zp > 0 { rPhoto[i] = zp / zc } else { farPhoto[i] = true }
            }
        }
        // Colore: media dei pixel della foto che cadono in ogni pixel del panorama.
        let toWorld = simd_float3x3(level)
        var count = [Float](repeating: 0, count: N)
        for y in 0..<photoH {
            for x in 0..<photoW {
                let d = toWorld * SIMD3((Float(x) + 0.5 - half.x) / photoF, -(Float(y) + 0.5 - half.y) / photoF, -1)
                let p = panoIndex(d)
                let i = (y * photoW + x) * 4
                color[p * 3] += Float(photoRGBA[i]) / 255
                color[p * 3 + 1] += Float(photoRGBA[i + 1]) / 255
                color[p * 3 + 2] += Float(photoRGBA[i + 2]) / 255
                count[p] += 1
            }
        }
        for p in 0..<N where frame[p] {
            if count[p] > 0 {
                for c in 0..<3 { color[p * 3 + c] /= count[p] }
            } else {
                let dc = toCamera * panoDirection(p % W, p / W)
                let zc = max(-dc.z, 1e-3)
                let u = min(max(Int(photoF * dc.x / zc + half.x), 0), photoW - 1)
                let v = min(max(Int(-photoF * dc.y / zc + half.y), 0), photoH - 1)
                for c in 0..<3 { color[p * 3 + c] = Float(photoRGBA[(v * photoW + u) * 4 + c]) / 255 }
            }
            weight[p] = .infinity
        }
        for p in 0..<N where !frame[p] { for c in 0..<3 { color[p * 3 + c] = 0 } }
    }

    // MARK: Salvataggi a passi

    private func saveFloats(_ values: [Float], _ name: String) {
        try? values.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: Self.file(name), options: .atomic)
    }

    private func loadFloats(_ name: String, count: Int) -> [Float]? {
        guard let data = try? Data(contentsOf: Self.file(name)), data.count == count * 4 else { return nil }
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    private func saveColorWork() {
        let bytes = color.map { UInt8(min(max($0 * 255, 0), 255).rounded()) }
        try? Data(bytes).write(to: Self.file("color.bin"), options: .atomic)
        saveFloats(weight.map { $0.isInfinite ? -1 : $0 }, "weight.bin")
    }

    private func saveDepthWork() {
        saveFloats(disp, "disp.bin")
        saveFloats(dweight.map { $0.isInfinite ? -1 : $0 }, "dweight.bin")
        saveFloats(farW.map { $0.isInfinite ? -1 : $0 }, "farw.bin")
    }

    private func loadWork() {
        let N = W * H
        if let bytes = try? Data(contentsOf: Self.file("color.bin")), bytes.count == N * 3,
           let w = loadFloats("weight.bin", count: N) {
            for p in 0..<N where !frame[p] {
                weight[p] = max(w[p], 0)
                for c in 0..<3 { color[p * 3 + c] = Float(bytes[p * 3 + c]) / 255 }
            }
        }
        if state.stage != "color", let d = loadFloats("disp.bin", count: N), let dw = loadFloats("dweight.bin", count: N),
           let fw = loadFloats("farw.bin", count: N) {
            disp = d
            dweight = dw.map { $0 < 0 ? .infinity : $0 }
            farW = fw.map { $0 < 0 ? .infinity : $0 }
        }
    }

    /// Anteprima del panorama (768×384) per l'avanzamento.
    func preview() -> CGImage? {
        let pw = 768, ph = 384
        var rgba = [UInt8](repeating: 255, count: pw * ph * 4)
        for y in 0..<ph {
            for x in 0..<pw {
                let p = (y * H / ph) * W + x * W / pw
                let o = (y * pw + x) * 4
                if weight[p] > 0 {
                    for c in 0..<3 { rgba[o + c] = UInt8(min(max(color[p * 3 + c] * 255, 0), 255)) }
                } else {
                    rgba[o] = 40; rgba[o + 1] = 40; rgba[o + 2] = 46
                }
            }
        }
        return Self.makeImage(rgba: rgba, width: pw, height: ph)
    }

    // MARK: - Esecuzione

    func run(progress: @escaping (Progress) -> Void, pause: @escaping () -> Bool,
             cancel: @escaping () -> Bool) throws -> Result {
        func wait() throws {
            while pause() && !cancel() { Thread.sleep(forTimeInterval: 0.5) }
            if cancel() { throw GenerateError.cancelled }
        }
        if state.stage == "color" {
            do {
                try colorStage(progress: progress, wait: wait)
            } catch GenerateError.cancelled {
                state.stoppedEarly = true
                state.notes.append("annullato al tassello \(state.planNext + 1)")
            } catch {
                state.stoppedEarly = true
                state.notes.append("panorama interrotto: \(error.localizedDescription)")
            }
            moebius?.unload()
            moebius = nil
            state.stage = "depth"
            Self.save(state)
        }
        if state.stage == "depth" {
            do {
                let depthWait: () throws -> Void = state.stoppedEarly ? {} : wait
                try depthStage(progress: progress, wait: depthWait)
            } catch GenerateError.cancelled {
                state.stoppedEarly = true
                state.notes.append("annullato nella profondità")
            }
            depthModel = nil
            finishDepth()
            state.stage = "splats"
            saveDepthWork()
            Self.save(state)
        }
        progress(Progress(phase: .splats, index: 0, total: 0, preview: nil))
        return try buildWorld(progress: progress)
    }

    // MARK: Fase 1: panorama colore

    private func colorStage(progress: (Progress) -> Void, wait: () throws -> Void) throws {
        let plan = Self.tilePlan()
        let variant = MoebiusVariant(rawValue: state.variant) ?? .ftPlaces2
        while state.planNext < plan.count {
            try wait()
            progress(Progress(phase: .panorama, index: state.planNext + 1, total: plan.count, preview: preview()))
            if moebius == nil {
                moebius = try MoebiusInpainter.load(variant: variant, steps: 8, guidance: 2, seed: state.seed)
            }
            let t = plan[state.planNext]
            try runTile(yaw: t.x, pitch: t.y, depth: 0)
            state.planNext += 1
            state.peakMB = max(state.peakMB, MoebiusInpainter.footprintMB())
            saveColorWork()
            Self.save(state)
        }
    }

    private static func angle(_ a: SIMD2<Float>, _ b: SIMD2<Float>) -> Float {
        let da = DepthSplats.direction(yaw: a.x * .pi / 180, pitch: a.y * .pi / 180)
        let db = DepthSplats.direction(yaw: b.x * .pi / 180, pitch: b.y * .pi / 180)
        return acos(min(max(simd_dot(da, db), -1), 1))
    }

    private static func midpoint(_ a: SIMD2<Float>, _ b: SIMD2<Float>) -> SIMD2<Float> {
        let m = simd_normalize(DepthSplats.direction(yaw: a.x * .pi / 180, pitch: a.y * .pi / 180)
                               + DepthSplats.direction(yaw: b.x * .pi / 180, pitch: b.y * .pi / 180))
        return SIMD2(atan2(-m.x, -m.z) * 180 / .pi, asin(min(max(m.y, -1), 1)) * 180 / .pi)
    }

    /// Un tassello: con meno del 40% di noto prima un tassello a metà strada dal più vicino già fatto.
    private func runTile(yaw: Float, pitch: Float, depth: Int) throws {
        let R = Self.tileRotation(yaw: yaw, pitch: pitch)
        var sampled = panoInTile(color, channels: 3, valid: { self.weight[$0] > 0 }, R: R)
        var known = sampled.all
        var frac = Float(known.reduce(0) { $0 + ($1 ? 1 : 0) }) / Float(n * n)
        if frac < Self.minTileKnown && depth < Self.maxSplit,
           let near = state.done.min(by: { Self.angle($0, SIMD2(yaw, pitch)) < Self.angle($1, SIMD2(yaw, pitch)) }) {
            let m = Self.midpoint(near, SIMD2(yaw, pitch))
            state.splits += 1
            try runTile(yaw: m.x, pitch: m.y, depth: depth + 1)
            sampled = panoInTile(color, channels: 3, valid: { self.weight[$0] > 0 }, R: R)
            known = sampled.all
            frac = Float(known.reduce(0) { $0 + ($1 ? 1 : 0) }) / Float(n * n)
        }
        let hole = known.map { !$0 }
        if hole.contains(true), let moebius {
            let mask = InpaintCrops.dilate(hole, width: n, height: n, steps: Self.maskGrow)
            // Ingresso: noti; ignoti col push-pull dei noti (niente nero al modello).
            var rgba = [UInt8](repeating: 255, count: n * n * 4)
            let wk = known.map { $0 ? Float(1) : 0 }
            for c in 0..<3 {
                var v = [Float](repeating: 0, count: n * n)
                for i in 0..<(n * n) where known[i] { v[i] = sampled.values[i * 3 + c] }
                let filled = DepthSplats.pushPull(v, wk, width: n, height: n)
                for i in 0..<(n * n) { rgba[i * 4 + c] = UInt8(min(max((known[i] ? v[i] : filled[i]) * 255, 0), 255)) }
            }
            moebius.setSeed(state.seed &+ UInt64(state.order.count))
            let start = Date()
            let raw = try moebius.predict(rgba: rgba, mask: mask)
            let seconds = Date().timeIntervalSince(start)
            state.colorSeconds += seconds
            state.colorCalls += 1
            UserDefaults.standard.set(state.colorSeconds / Double(state.colorCalls), forKey: "gen.moebiusSeconds")
            // Guadagno e offset per canale sull'anello noto, poi pasteBack fuori dalla maschera.
            var tile = [Float](repeating: 0, count: n * n * 3)
            for c in 0..<3 {
                var xs: [Float] = []
                var ys: [Float] = []
                for i in 0..<(n * n) where mask[i] && known[i] {
                    xs.append(raw[i * 3 + c])
                    ys.append(sampled.values[i * 3 + c])
                }
                var fit: (s: Float, o: Float) = (1, 0)
                if xs.count >= 20 {
                    let f = DepthSplats.robustAffine(x: xs, y: ys, fixedScale: nil)
                    if f.s > 0 { fit = (f.s, f.o) }
                }
                for i in 0..<(n * n) {
                    tile[i * 3 + c] = mask[i] ? min(max(fit.s * raw[i * 3 + c] + fit.o, 0), 1) : sampled.values[i * 3 + c]
                }
            }
            let writes = tileWrites(R: R, yaw: yaw, pitch: pitch, mask: mask, unknown: { self.weight[$0] == 0 })
            for (idx, w, u, v) in writes {
                let old = weight[idx]
                for c in 0..<3 {
                    let value = bilinear(tile, channels: 3, u, v, c)
                    color[idx * 3 + c] = (color[idx * 3 + c] * old + value * w) / (old + w)
                }
                weight[idx] = old + w
            }
        }
        state.order.append(Tile(yaw: yaw, pitch: pitch, known: frac))
        state.done.append(SIMD2(yaw, pitch))
    }

    // MARK: Fase 2: panorama profondità

    private func depthStage(progress: (Progress) -> Void, wait: () throws -> Void) throws {
        let N = W * H
        if disp.count != N {
            disp = rPhoto.map { $0 > 0 ? 1 / $0 : 0 }
            dweight = (0..<N).map { frame[$0] && rPhoto[$0] > 0 ? Float.infinity : Float(0) }
            farW = farPhoto.map { $0 ? Float.infinity : Float(0) }
        }
        // Colori ancora ignoti (panorama interrotto): push-pull, solo per Depth Anything.
        var tileColor = color
        if weight.contains(where: { $0 == 0 }) {
            let pp = pushPullWrap(color, channels: 3, known: weight.map { $0 > 0 })
            for p in 0..<N where weight[p] == 0 { for c in 0..<3 { tileColor[p * 3 + c] = pp[p * 3 + c] } }
        }
        if depthModel == nil { depthModel = try? DepthModel.load() }
        guard let depthModel else {
            state.notes.append("Depth Anything non caricato: profondità push-pull")
            return
        }
        while state.depthNext < state.order.count {
            try wait()
            progress(Progress(phase: .depth, index: state.depthNext + 1, total: state.order.count, preview: nil))
            let start = Date()
            depthTile(state.order[state.depthNext], model: depthModel, tileColor: tileColor)
            state.depthSeconds += Date().timeIntervalSince(start)
            state.depthNext += 1
            saveDepthWork()
            Self.save(state)
        }
    }

    private func depthTile(_ t: Tile, model: DepthModel, tileColor: [Float]) {
        let R = Self.tileRotation(yaw: t.yaw, pitch: t.pitch)
        let nn = n * n
        let near = panoInTile(disp, channels: 1, valid: { self.dweight[$0] > 0 }, R: R)
        let farVote = panoInTile(farVotes(), channels: 1, valid: { self.farW[$0] > 0 }, R: R)
        let anyKnown = panoInTile(disp, channels: 1, valid: { self.dweight[$0] > 0 || self.farW[$0] > 0 }, R: R).all
        var hole = [Bool](repeating: false, count: nn)
        var knownNear = [Bool](repeating: false, count: nn)
        var knownFar = [Bool](repeating: false, count: nn)
        var planar = [Float](repeating: 0, count: nn)
        var norm = [Float](repeating: 1, count: nn)
        for y in 0..<n {
            for x in 0..<n {
                let i = y * n + x
                let cx = (Float(x) + 0.5 - Float(n) / 2) / tf, cy = (Float(y) + 0.5 - Float(n) / 2) / tf
                norm[i] = (cx * cx + cy * cy + 1).squareRoot()
                knownNear[i] = near.all[i] && near.values[i] > 0
                knownFar[i] = farVote.all[i] && farVote.values[i] > 0.5 && !knownNear[i]
                hole[i] = !anyKnown[i]
                planar[i] = near.values[i] * norm[i]
            }
        }
        guard hole.contains(true) else { return }
        let mask = InpaintCrops.dilate(hole, width: n, height: n, steps: Self.maskGrow)
        let image = panoInTile(tileColor, channels: 3, valid: { _ in true }, R: R).values
        var rgba = [UInt8](repeating: 255, count: nn * 4)
        for i in 0..<nn { for c in 0..<3 { rgba[i * 4 + c] = UInt8(min(max(image[i * 3 + c] * 255, 0), 255)) } }
        let scene = state.scene
        let threshold = scene.farThreshold
        let rangeFar: Float = scene == .indoor ? 6 : 50
        let closing = Self.isClosing(t.yaw)
        var out = [Float](repeating: 0, count: nn)
        var good = [Bool](repeating: false, count: nn)
        var outFar = [Bool](repeating: false, count: nn)
        let bh = n * 3 / 4
        for b0 in [0, n - bh] {
            guard let img = WorldGenerator.makeImage(rgba: Array(rgba[(b0 * n * 4)..<((b0 + bh) * n * 4)]), width: n, height: bh),
                  let map = try? model.predict(img) else { continue }
            let band = DepthSplats.sample(map, width: n, height: bh)
            var est = [Float](repeating: .nan, count: nn)
            for k in 0..<(n * bh) { est[b0 * n + k] = band[k] }
            let rows = b0 == 0 ? 0..<(n / 2) : (n / 2)..<n
            var xs: [Float] = [], ys: [Float] = [], sx: [Int] = []
            for y in b0..<(b0 + bh) {
                for x in 0..<n {
                    let i = y * n + x
                    guard knownNear[i], !mask[i], est[i].isFinite else { continue }
                    xs.append(est[i]); ys.append(planar[i]); sx.append(x)
                }
            }
            // Cielo come il lontano già noto nella fascia (non dipende dall'aggancio).
            var likeFar = [Bool](repeating: false, count: nn)
            var ef: [Float] = []
            for y in b0..<(b0 + bh) { for x in 0..<n where knownFar[y * n + x] && est[y * n + x].isFinite { ef.append(est[y * n + x]) } }
            if ef.count >= Self.minKnown {
                ef.sort()
                let ref = ef[ef.count / 2]
                var dev = ef.map { abs($0 - ref) }
                dev.sort()
                let sig = 1.4826 * dev[dev.count / 2] + 1e-6
                for y in rows { for x in 0..<n where mask[y * n + x] && est[y * n + x] <= ref + 3 * sig { likeFar[y * n + x] = true } }
            }
            let fit = DepthSplats.robustAffine(x: xs, y: ys, fixedScale: nil)
            if fit.used >= Self.minKnown && fit.residual <= Self.maxResidual && fit.s > 0 {
                state.fits.append(fit.residual)
                var offLeft = fit.o, offRight = fit.o
                if closing {
                    for side in 0..<2 {
                        var lx: [Float] = [], ly: [Float] = []
                        for k in xs.indices where (side == 0 ? sx[k] < n / 3 : sx[k] >= 2 * n / 3) {
                            lx.append(xs[k]); ly.append(ys[k])
                        }
                        guard lx.count >= Self.minRing else { continue }
                        let local = DepthSplats.robustAffine(x: lx, y: ly, fixedScale: fit.s)
                        if local.used >= Self.minRing && local.residual <= Self.maxResidual {
                            if side == 0 { offLeft = local.o } else { offRight = local.o }
                        }
                    }
                    state.closingPairs += 1
                }
                for y in rows {
                    for x in 0..<n {
                        let i = y * n + x
                        guard mask[i], est[i].isFinite else { continue }
                        var off = fit.o
                        if closing {
                            let tt = min(max((Float(x) - Float(n) / 6) / (Float(n) * 2 / 3), 0), 1)
                            off = (1 - tt) * offLeft + tt * offRight
                        }
                        var dr = (fit.s * est[i] + off) / norm[i]
                        if let threshold, dr < max(1 / threshold, skyInverse) || likeFar[i] {
                            outFar[i] = true
                            continue
                        }
                        guard dr.isFinite else { continue }
                        dr = max(dr, scene == .indoor ? 1 / rangeFar : 1e-6)
                        out[i] = dr
                        good[i] = true
                    }
                }
            } else if threshold != nil {
                for i in 0..<nn where likeFar[i] { outFar[i] = true }
            }
        }
        // Scrittura: vicino (fusione sfumata in disparità) e voti per il lontano.
        let unknown: (Int) -> Bool = { !(self.dweight[$0] > 0 || self.farW[$0] > 0) }
        let nearMask = (0..<nn).map { mask[$0] && good[$0] }
        let farMask = (0..<nn).map { mask[$0] && outFar[$0] }
        for (idx, w, u, v) in tileWrites(R: R, yaw: t.yaw, pitch: t.pitch, mask: nearMask, unknown: unknown) {
            let value = bilinear(out, channels: 1, u, v, 0)
            let old = dweight[idx]
            disp[idx] = (disp[idx] * old + value * w) / (old + w)
            dweight[idx] = old + w
        }
        for (idx, w, _, _) in tileWrites(R: R, yaw: t.yaw, pitch: t.pitch, mask: farMask, unknown: unknown) {
            farW[idx] += w
        }
    }

    /// 1 dove il lontano vince sul vicino.
    private func farVotes() -> [Float] {
        (0..<(W * H)).map { farW[$0] > dweight[$0] ? 1 : 0 }
    }

    /// Push-pull con giro in x (copia di un quarto a sinistra e a destra).
    private func pushPullWrap(_ values: [Float], channels: Int, known: [Bool]) -> [Float] {
        let pad = W / 4
        let pw = W + 2 * pad
        var out = values
        var wk = [Float](repeating: 0, count: pw * H)
        for y in 0..<H { for x in 0..<pw where known[y * W + ((x - pad + W) % W)] { wk[y * pw + x] = 1 } }
        for c in 0..<channels {
            var v = [Float](repeating: 0, count: pw * H)
            for y in 0..<H {
                for x in 0..<pw {
                    let p = y * W + ((x - pad + W) % W)
                    if known[p] { v[y * pw + x] = values[p * channels + c] }
                }
            }
            let filled = DepthSplats.pushPull(v, wk, width: pw, height: H)
            for y in 0..<H { for x in 0..<W { out[(y * W + x) * channels + c] = filled[y * pw + x + pad] } }
        }
        return out
    }

    /// Fine della profondità: residui col push-pull, poi raggio (0 = lontano).
    private var radius: [Float] = []
    private var isFar: [Bool] = []

    private func finishDepth() {
        let N = W * H
        if disp.count != N {
            disp = rPhoto.map { $0 > 0 ? 1 / $0 : 0 }
            dweight = (0..<N).map { frame[$0] && rPhoto[$0] > 0 ? Float.infinity : Float(0) }
            farW = farPhoto.map { $0 ? Float.infinity : Float(0) }
        }
        let left = (0..<N).map { !(dweight[$0] > 0 || farW[$0] > 0) }
        if left.contains(true) {
            let pp = pushPullWrap(disp, channels: 1, known: dweight.map { $0 > 0 })
            for p in 0..<N where left[p] {
                disp[p] = pp[p]
                dweight[p] = 1
            }
        }
    }

    private func computeRadius() {
        let N = W * H
        isFar = (0..<N).map { p in
            let far = farW[p] > dweight[p] || farPhoto[p]
            return far && !(frame[p] && !farPhoto[p])
        }
        radius = (0..<N).map { isFar[$0] || disp[$0] <= 0 ? 0 : 1 / max(disp[$0], 1e-9) }
    }

    // MARK: Fase 3: splat e salvataggio

    private func buildWorld(progress: (Progress) -> Void) throws -> Result {
        computeRadius()
        let N = W * H
        let s = state.worldScale
        let c0 = SplatPoint.Color.SH_C0
        let magenta = SIMD3<Float>(1, 0, 1)
        let colorKnown = weight.map { $0 > 0 }

        // Raggio del vicino con i pixel "volanti" al lato più vicino (v16); le pelli restano.
        var rn = (0..<N).map { isFar[$0] ? Float(0) : radius[$0] }
        var edges = DepthSplats.depthEdges(rn, width: W, height: H)
        DepthSplats.snapEdges(&rn, width: W, height: H, radius: 2, near: DepthSplats.edgePixels(edges, width: W, height: H))
        edges = DepthSplats.depthEdges(rn, width: W, height: H)
        let normals = panoNormals(rn, edges: edges)

        // Strato vicino generato: una colonna ogni round(1/cos(pitch)); oltre il tetto passo 2.
        func rowStep(_ y: Int) -> Int { max(1, Int((1 / max(rowCos[y], 1e-3)).rounded())) }
        var candidates = 0
        for y in 0..<H {
            let k = rowStep(y)
            for x in stride(from: 0, to: W, by: k) {
                let p = y * W + x
                if !frame[p] && !isFar[p] && rn[p] > 0 && colorKnown[p] { candidates += 1 }
            }
        }
        let step = candidates > Self.maxGenerated ? 2 : 1
        let cosTangent = cos(DepthSplats.tangentMinAngle * .pi / 180)
        var generated: [EncodedSplatPoint] = []
        generated.reserveCapacity(candidates / (step * step) + 1)
        let ang = Float.pi / Float(H)
        for y in stride(from: 0, to: H, by: step) {
            let k = rowStep(y)
            for x in stride(from: 0, to: W, by: k * step) {
                let p = y * W + x
                guard !frame[p], !isFar[p], rn[p] > 0, colorKnown[p] else { continue }
                let ray = panoDirection(x, y)
                let pos = ray * rn[p]
                let rad = Self.discRadius * rn[p] * ang * max(1, Float(k) * rowCos[y]) * Float(step) * s
                var nrm = normals[p]
                let cosA = abs(simd_dot(ray, nrm))
                var stretch: Float = 1
                if cosA > cosTangent {
                    nrm = ray
                } else {
                    stretch = min(1 / max(cosA, 1e-3), DepthSplats.maxStretch)
                }
                var along = ray - simd_dot(ray, nrm) * nrm
                if simd_length(along) > 1e-4 {
                    along = simd_normalize(along)
                } else {
                    let helper: SIMD3<Float> = abs(nrm.y) < 0.9 ? SIMD3(0, 1, 0) : SIMD3(1, 0, 0)
                    along = simd_normalize(simd_cross(nrm, helper))
                }
                let side = simd_cross(nrm, along)
                let col = state.highlight ? magenta : SIMD3(color[p * 3], color[p * 3 + 1], color[p * 3 + 2])
                generated.append(EncodedSplatPoint(position: pos * s, colorSH0: (col - 0.5) / c0, opacity: 0.98,
                                                   scale: SIMD3(rad * stretch, rad, rad * 0.3),
                                                   rotation: simd_quatf(simd_float3x3(columns: (along, side, nrm)))))
            }
        }

        // Strato lontano generato: celle farCell × farCell a farRadius (sola rotazione nel visore).
        var far: [EncodedSplatPoint] = []
        let rp = Self.discRadius * Self.farRadius * ang * Float(Self.farCell) * s
        for y in stride(from: 0, to: H, by: Self.farCell) {
            let kc = rowStep(y)
            for x in stride(from: 0, to: W, by: Self.farCell * kc) {
                let p = y * W + x
                guard !frame[p], isFar[p], colorKnown[p] else { continue }
                let yaw = (0.5 - (Float(x) + 0.5) / Float(W)) * 2 * .pi
                let pitch = (0.5 - (Float(y) + 0.5) / Float(H)) * .pi
                let dir = panoDirection(x, y)
                let eYaw = SIMD3<Float>(-cos(yaw), 0, sin(yaw))
                let ePitch = SIMD3<Float>(sin(yaw) * sin(pitch), cos(pitch), cos(yaw) * sin(pitch))
                let ry = rp * max(1, Float(kc) * rowCos[y])
                let col = state.highlight ? magenta : SIMD3(color[p * 3], color[p * 3 + 1], color[p * 3 + 2])
                far.append(EncodedSplatPoint(position: dir * Self.farRadius * s, colorSH0: (col - 0.5) / c0, opacity: 0.98,
                                             scale: SIMD3(ry, rp, rp * 0.3),
                                             rotation: simd_quatf(simd_float3x3(columns: (eYaw, ePitch, dir)))))
            }
        }

        // Foto 3D livellata (splat originali a piena risoluzione) e suo strato lontano senza estensione.
        progress(Progress(phase: .save, index: 0, total: 0, preview: nil))
        guard let photo = SceneStore.list().first(where: { $0.id == state.photoID }) else { throw GenerateError.noBasis }
        var points = try SceneStore.loadPoints(photo)
        let photoFar = min(max(photo.farCount ?? 0, 0), points.count)
        points.removeLast(photoFar)
        let rotation = simd_float3x3(level)
        var base: [EncodedSplatPoint] = []
        base.reserveCapacity(points.count)
        for point in points {
            base.append(EncodedSplatPoint(position: level.act(point.positionVector), colorSH0: point.sh0,
                                          opacity: point.opacityValue,
                                          covariance: rotation * point.covarianceMatrix * rotation.transpose))
        }
        points = []
        let fog = SIMD3<Float>(state.fogColor.count == 3 ? state.fogColor[0] : 0.8,
                               state.fogColor.count == 3 ? state.fogColor[1] : 0.8,
                               state.fogColor.count == 3 ? state.fogColor[2] : 0.8)
        let photoFarLayer = DepthSplats.farLayer(rgba: photoRGBA, far: photoDepth.map { $0 == 0 }, width: photoW,
                                                 height: photoH, focal: photoF, fogColor: fog, worldScale: s,
                                                 withExtension: false)
        var farAll: [EncodedSplatPoint] = []
        farAll.reserveCapacity(photoFarLayer.points.count + far.count)
        for point in photoFarLayer.points {
            farAll.append(EncodedSplatPoint(position: level.act(point.positionVector), colorSH0: point.sh0,
                                            opacity: point.opacityValue,
                                            covariance: rotation * point.covarianceMatrix * rotation.transpose))
        }
        farAll.append(contentsOf: far)

        let formatter = DateFormatter()
        formatter.dateStyle = .short
        formatter.timeStyle = .short
        let roam = state.roamValue
        let meta = SavedScene(id: UUID(), name: "Generato – \(formatter.string(from: Date()))", date: Date(),
                              splatCount: base.count + generated.count + farAll.count,
                              isSpatial: photo.isSpatial, baselineMeters: photo.baselineMeters,
                              fogColor: state.fogColor, fogDistance: nil, isWorld: true, hasBasis: false,
                              sceneKind: state.sceneKind, farCount: farAll.count, generatedCount: generated.count,
                              source: SavedScene.Kind.generated.rawValue, photoID: state.photoID, seed: state.seed,
                              roam: roam.rawValue)
        try base.withUnsafeBufferPointer { b in
            try (generated + farAll).withUnsafeBufferPointer { e in
                try SceneStore.save(points: b, extra: e, meta: meta)
            }
        }
        let rgb = color.map { UInt8(min(max($0 * 255, 0), 255).rounded()) }
        try SceneStore.savePanorama(color: rgb, radius: radius, jpeg: panoramaImage(rgb), for: meta.id)
        if let thumb = thumbnailImage(rgb) { SceneStore.saveThumbnail(thumb, for: meta.id) }
        // "Solo guardarmi attorno": zona minima attorno al punto di scatto.
        let height = state.cameraHeight ?? floorHeight(rn) ?? 1.5
        var cells = Set<SIMD2<Int32>>()
        for i: Int32 in -2...1 { for k: Int32 in -2...1 { cells.insert(SIMD2(i, k)) } }
        try SceneStore.saveZone(WalkZone(cells: cells, cameraHeight: height, fallback: false), for: meta.id)

        var walk: WorldBuilder.State?
        if roam != .look && !state.stoppedEarly {
            var settings = WorldBuilder.Settings()
            settings.viewStep = state.viewStep
            settings.highlight = state.highlight
            settings.variant = state.variant
            settings.worldScale = s
            settings.maxViews = roam.maxViews
            walk = try? WorldBuilder.preparePanorama(scene: meta, settings: settings, cameraHeight: height,
                                                     radius: roam.radius(state.scene), roam: roam.rawValue)
        }
        Self.discardPending()
        return Result(scene: meta, walk: walk, summary: summary(generated: generated.count, far: far.count,
                                                                photoSplats: base.count, step: step))
    }

    /// Normali dal panorama: tangenti dai vicini senza salto (giro in x), disparità lisciata come la v16.
    private func panoNormals(_ r: [Float], edges: DepthSplats.Edges) -> [SIMD3<Float>] {
        let ds = DepthSplats.smoothDisparity(z: r, edges: edges, width: W, height: H, radius: DepthSplats.normalRadius)
        @inline(__always) func point(_ x: Int, _ y: Int) -> SIMD3<Float> {
            let v = ds[y * W + x]
            return panoDirection(x, y) * (v > 0 ? 1 / v : 0)
        }
        var normals = [SIMD3<Float>](repeating: SIMD3(0, 0, 1), count: W * H)
        for y in 0..<H {
            for x in 0..<W {
                let i = y * W + x
                guard r[i] > 0 else { continue }
                let xr = (x + 1) % W, xl = (x - 1 + W) % W
                let fx = x < W - 1 ? (!edges.x[i] && r[i + 1] > 0) : r[y * W] > 0
                let bx = x > 0 ? (!edges.x[i - 1] && r[i - 1] > 0) : r[y * W + W - 1] > 0
                let fy = y < H - 1 && !edges.y[i] && r[i + W] > 0
                let by = y > 0 && !edges.y[i - W] && r[i - W] > 0
                let p = point(x, y)
                var tx = SIMD3<Float>.zero, ty = SIMD3<Float>.zero
                if fx && bx { tx = 0.5 * (point(xr, y) - point(xl, y)) }
                else if fx { tx = point(xr, y) - p }
                else if bx { tx = p - point(xl, y) }
                if fy && by { ty = 0.5 * (point(x, y + 1) - point(x, y - 1)) }
                else if fy { ty = point(x, y + 1) - p }
                else if by { ty = p - point(x, y - 1) }
                let nrm = simd_cross(tx, ty)
                let length = simd_length(nrm)
                normals[i] = (fx || bx) && (fy || by) && length > 1e-12 ? nrm / length : -panoDirection(x, y)
            }
        }
        return normals
    }

    /// Altezza della camera dal panorama (senza pavimento nella foto): il piano orizzontale con più punti
    /// sotto la camera (tolleranza 1 cm + 2% della distanza), tra 0,3 e 3 m, almeno il 3% dei punti.
    private func floorHeight(_ r: [Float]) -> Float? {
        var heights: [Float] = []
        for y in stride(from: H / 2, to: H, by: 2) {
            for x in stride(from: 0, to: W, by: 2) {
                let p = y * W + x
                guard r[p] > 0 else { continue }
                let pos = panoDirection(x, y) * r[p]
                if pos.y < -0.3 && pos.y > -3 && simd_length(SIMD2(pos.x, pos.z)) < 15 { heights.append(-pos.y) }
            }
        }
        guard heights.count >= 100 else { return nil }
        var best: Float?
        var bestCount = 0
        var h: Float = 0.3
        while h <= 3 {
            let tol = 0.01 + 0.02 * h
            let count = heights.reduce(0) { $0 + (abs($1 - h) < tol ? 1 : 0) }
            if count > bestCount { bestCount = count; best = h }
            h += 0.02
        }
        guard Float(bestCount) >= 0.03 * Float(heights.count) else { return nil }
        return best
    }

    private func panoramaImage(_ rgb: [UInt8]) -> CGImage? {
        var rgba = [UInt8](repeating: 255, count: W * H * 4)
        for p in 0..<(W * H) { for c in 0..<3 { rgba[p * 4 + c] = rgb[p * 3 + c] } }
        return Self.makeImage(rgba: rgba, width: W, height: H)
    }

    /// Miniatura: ritaglio 4:3 del panorama attorno alla direzione della foto (yaw 0, ±45°).
    private func thumbnailImage(_ rgb: [UInt8]) -> CGImage? {
        let tw = W / 4, th = tw * 3 / 4
        let x0 = W / 2 - tw / 2, y0 = H / 2 - th / 2
        var rgba = [UInt8](repeating: 255, count: tw * th * 4)
        for y in 0..<th {
            for x in 0..<tw {
                let p = (y0 + y) * W + x0 + x
                for c in 0..<3 { rgba[(y * tw + x) * 4 + c] = rgb[p * 3 + c] }
            }
        }
        return Self.makeImage(rgba: rgba, width: tw, height: th)
    }

    /// "Genera mondo: panorama N tasselli (S passi spezzati), Moebius C chiamate (a s/chiamata), noto minimo X%;
    /// profondità T tasselli, residuo mediano R%; splat …; orizzonte …; seme" + note.
    private func summary(generated: Int, far: Int, photoSplats: Int, step: Int) -> String {
        let fits = state.fits.sorted()
        let residual = fits.isEmpty ? 0 : fits[fits.count / 2]
        let minKnown = state.order.map(\.known).min() ?? 0
        var text = String(format: "Genera mondo: panorama %ld tasselli (%ld passi spezzati), Moebius %ld chiamate (%.1f s/chiamata, totale %.1f min), noto minimo nei tasselli %.0f%%; profondità %ld tasselli in %.0f s, residuo mediano degli agganci %.1f%%, chiusura del giro %ld fasce; splat: foto %ld, generati %ld%@, lontano generato %ld; orizzonte: %@; seme %llu; memoria di picco %ld MB.",
                          state.order.count, state.splits, state.colorCalls,
                          state.colorSeconds / Double(max(state.colorCalls, 1)), state.colorSeconds / 60,
                          100 * minKnown, state.depthNext, state.depthSeconds, 100 * residual, state.closingPairs,
                          photoSplats, generated, step > 1 ? " (passo 2)" : "", far, state.levelSource,
                          state.seed, state.peakMB)
        if state.stoppedEarly { text += " Mondo parziale: i buchi restano nebbia, niente camminata." }
        if !state.notes.isEmpty { text += " Note: " + state.notes.joined(separator: "; ") + "." }
        return text
    }
}
