import CoreGraphics
import Foundation
import MetalSplatter
import simd
import SplatIO

/// "Crea mondo" da una foto già ricostruita (stessa logica, nomi e parametri di tools/world_test.py):
/// 1. zona percorribile dal pavimento (RANSAC) e punti di vista virtuali sulla zona;
/// 2. per ogni vista: proiezione in avanti degli splat con z-buffer, buchi = componenti scoperte;
///    solo i buchi CHIUSI (≥ 70% del contorno noto, dentro la foto) vengono riempiti
///    (Moebius, altrimenti LaMa), con guadagno e offset per canale sull'anello noto;
///    gli altri restano vuoti: nebbia, niente invenzioni fuori dalla foto;
/// 3. profondità dei pixel riempiti: Depth Anything su due fasce 512×384 della vista, allineato in
///    disparità ai pixel noti (robustAffine della v14), poi offset per buco sull'anello;
/// 4. sollevamento: dischi rivolti alla vista, nascosti dietro le superfici della foto,
///    voxel anti-doppioni come SceneFusion.
/// Lavoro a passi: dopo ogni vista si salva lo stato (cartella Documents/Mondi/lavoro), così si
/// riprende dopo una pausa o un riavvio.
final class WorldBuilder: @unchecked Sendable {
    // Parametri (tools/world_test.py)
    static let yaws: [Float] = [-35, 0, 35]
    static let closedRatio: Float = 0.70
    static let outsideTolerance: Float = 0.01
    static let minHole: Float = 0.0005
    static let maxResidual: Float = 0.08
    static let minKnown = 200
    static let minRing = 40
    static let discRadius: Float = 0.6

    struct Settings: Codable {
        var viewStep: Float = 0.75
        var highlight = false
        var viewSize = 512
        var fovDegrees: Float = 60
        var maxViews = 60
        var variant: String = MoebiusVariant.ftPlaces2.rawValue
        var worldScale: Float = 10
    }

    struct View: Codable {
        var position: SIMD3<Float>
        var yaw: Float
    }

    struct State: Codable {
        var sourceID: UUID
        var sourceName: String
        var settings: Settings
        var views: [View]
        var zone: WalkZone
        /// Mondo livellato <- camera della foto (quaternione: ix, iy, iz, r).
        var leveling: SIMD4<Float>
        var fogColor: [Float]
        var sceneKind: String
        var next = 0
        var discarded = 0
        var closedPixels = 0
        var filledPixels = 0
        var fogSum: Double = 0
        var fogViews = 0
        var generated = 0
        var seconds: Double = 0
        var peakMB = 0
        var notes: [String] = []
        var stoppedEarly = false
        var created = Date()
        /// v17: camminata di "Genera mondo" sulla scena a 360° (sorgente = la scena generata).
        var panorama: PanoramaLink? = nil

        var levelingQuat: simd_quatf { simd_quatf(vector: leveling) }
    }

    /// v17: dati della camminata sul mondo generato.
    struct PanoramaLink: Codable {
        var roam: String
        var radius: Float?
    }

    enum Phase: String {
        case project = "proietto"
        case fill = "riempio"
        case depth = "profondità"
        case merge = "unisco"
    }

    enum WorldError: LocalizedError {
        case noBasis
        case noViews
        case cancelled
        var errorDescription: String? {
            switch self {
            case .noBasis: return "Questa scena non ha i dati della foto: rifai la foto 3D con la v15."
            case .noViews: return "Nessun punto di vista nella zona percorribile."
            case .cancelled: return "Annullato."
            }
        }
    }

    // MARK: - Cartella del lavoro in corso

    static var folder: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let url = docs.appendingPathComponent("Mondi/lavoro", isDirectory: true)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private static var stateURL: URL { folder.appendingPathComponent("state.json") }
    private static var generatedURL: URL { folder.appendingPathComponent("generated.bin") }

    static func pending() -> State? {
        guard let data = try? Data(contentsOf: stateURL) else { return nil }
        return try? JSONDecoder().decode(State.self, from: data)
    }

    static func discardPending() {
        try? FileManager.default.removeItem(at: stateURL)
        try? FileManager.default.removeItem(at: generatedURL)
    }

    private static func save(_ state: State) {
        try? JSONEncoder().encode(state).write(to: stateURL, options: .atomic)
    }

    // MARK: - Preparazione: zona e punti di vista

    /// Zona percorribile e viste (dal punto di scatto verso l'esterno, al massimo `maxViews`).
    static func prepare(source: SavedScene, settings: Settings) throws -> State {
        guard let basis = SceneStore.loadBasis(source.id) else { throw WorldError.noBasis }
        let info = basis.info, z = basis.depth
        let w = info.width, h = info.height, f = info.focal
        let floor = info.floor
        let level = floor?.leveling ?? simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        let cameraHeight = floor?.d ?? 1.5
        let mask = floor?.inliers(z: z, width: w, height: h, focal: f) ?? [Bool](repeating: false, count: w * h)

        var floorPoints: [SIMD3<Float>] = []
        var obstacles = Set<SIMD2<Int32>>()
        let obstacleCell: Float = 0.1
        for y in stride(from: 0, to: h, by: 2) {
            for x in stride(from: 0, to: w, by: 2) {
                let i = y * w + x
                guard z[i] > 0 else { continue }
                let p = level.act(FloorPlane.point(x: x, y: y, z: z[i], width: w, height: h, focal: f))
                if mask[i] {
                    floorPoints.append(p)
                } else {
                    let height = p.y + cameraHeight
                    if height > 0.15 && height < cameraHeight + 0.3 {
                        obstacles.insert(SIMD2(Int32((p.x / obstacleCell).rounded(.down)),
                                               Int32((p.z / obstacleCell).rounded(.down))))
                    }
                }
            }
        }
        let forward3 = level.act(SIMD3<Float>(0, 0, -1))
        var forward = SIMD2<Float>(forward3.x, forward3.z)
        forward = simd_length(forward) > 1e-4 ? simd_normalize(forward) : SIMD2(0, -1)
        let zone = WalkZone.make(floorPoints: floorPoints, cameraHeight: cameraHeight, forward: forward)
        let forwardYaw = atan2(-forward.x, -forward.y)

        // Griglia dei punti di vista sulla zona, senza ostacoli entro 0,35 m.
        let step = settings.viewStep
        var lo = SIMD2<Float>(repeating: .greatestFiniteMagnitude)
        var hi = SIMD2<Float>(repeating: -.greatestFiniteMagnitude)
        for c in zone.cells {
            let p = SIMD2<Float>(Float(c.x), Float(c.y)) * zone.cell
            lo = simd_min(lo, p)
            hi = simd_max(hi, p + zone.cell)
        }
        var spots: [(Float, SIMD2<Float>)] = []
        if !zone.cells.isEmpty {
            var gx = (lo.x / step).rounded(.down) * step
            while gx <= hi.x {
                var gz = (lo.y / step).rounded(.down) * step
                while gz <= hi.y {
                    let distance = simd_length(SIMD2(gx, gz))
                    if distance >= 0.3, zone.contains(x: gx, z: gz),
                       !nearObstacle(obstacles, cell: obstacleCell, x: gx, z: gz, radius: 0.35) {
                        spots.append((distance, SIMD2(gx, gz)))
                    }
                    gz += step
                }
                gx += step
            }
        }
        spots.sort { $0.0 < $1.0 }
        var views: [View] = []
        for (_, p) in spots {
            for yaw in yaws {
                views.append(View(position: SIMD3(p.x, 0, p.y), yaw: forwardYaw + yaw * .pi / 180))
            }
        }
        if views.count > settings.maxViews { views = Array(views.prefix(settings.maxViews)) }

        return State(sourceID: source.id, sourceName: source.name, settings: settings, views: views, zone: zone,
                     leveling: level.vector, fogColor: info.fogColor, sceneKind: info.scene)
    }

    private static func nearObstacle(_ cells: Set<SIMD2<Int32>>, cell: Float, x: Float, z: Float, radius: Float) -> Bool {
        let r = Int32((radius / cell).rounded(.up))
        let cx = Int32((x / cell).rounded(.down)), cz = Int32((z / cell).rounded(.down))
        for dx in -r...r {
            for dz in -r...r {
                let mid = SIMD2<Float>(Float(cx + dx) + 0.5, Float(cz + dz) + 0.5) * cell
                if simd_distance(mid, SIMD2(x, z)) <= radius + cell * 0.71,
                   cells.contains(SIMD2(cx + dx, cz + dz)) { return true }
            }
        }
        return false
    }

    /// v17: zona e viste sul mondo generato a 360° (già livellato): pavimento a −cameraHeight su tutta la
    /// scena (tolleranza 1 cm + 2% della distanza), zona entro `radius` (nil = intera), 6 viste ogni 60°.
    static func preparePanorama(scene: SavedScene, settings: Settings, cameraHeight: Float, radius: Float?,
                                roam: String) throws -> State {
        let points = try SceneStore.loadPoints(scene)
        let far = min(max(scene.farCount ?? 0, 0), points.count)
        let s = settings.worldScale
        var floorPoints: [SIMD3<Float>] = []
        var obstacles = Set<SIMD2<Int32>>()
        let obstacleCell: Float = 0.1
        for k in stride(from: 0, to: points.count - far, by: 2) {
            let p = points[k].positionVector / s
            let distance = simd_length(p)
            if abs(p.y + cameraHeight) < FloorPlane.tolerance(depth: distance) {
                floorPoints.append(p)
            } else {
                let height = p.y + cameraHeight
                if height > 0.15 && height < cameraHeight + 0.3 {
                    obstacles.insert(SIMD2(Int32((p.x / obstacleCell).rounded(.down)),
                                           Int32((p.z / obstacleCell).rounded(.down))))
                }
            }
        }
        var zone = WalkZone.make(floorPoints: floorPoints, cameraHeight: cameraHeight, forward: SIMD2(0, -1))
        if let radius {
            let kept = zone.cells.filter { simd_length((SIMD2<Float>(Float($0.x), Float($0.y)) + 0.5) * zone.cell) <= radius }
            zone = WalkZone(cells: Set(kept), cameraHeight: cameraHeight, fallback: zone.fallback)
        }
        let step = settings.viewStep
        var lo = SIMD2<Float>(repeating: .greatestFiniteMagnitude)
        var hi = SIMD2<Float>(repeating: -.greatestFiniteMagnitude)
        for c in zone.cells {
            let p = SIMD2<Float>(Float(c.x), Float(c.y)) * zone.cell
            lo = simd_min(lo, p)
            hi = simd_max(hi, p + zone.cell)
        }
        var spots: [(Float, SIMD2<Float>)] = []
        if !zone.cells.isEmpty {
            var gx = (lo.x / step).rounded(.down) * step
            while gx <= hi.x {
                var gz = (lo.y / step).rounded(.down) * step
                while gz <= hi.y {
                    let distance = simd_length(SIMD2(gx, gz))
                    if distance >= 0.3, zone.contains(x: gx, z: gz),
                       !nearObstacle(obstacles, cell: obstacleCell, x: gx, z: gz, radius: 0.35) {
                        spots.append((distance, SIMD2(gx, gz)))
                    }
                    gz += step
                }
                gx += step
            }
        }
        spots.sort { $0.0 < $1.0 }
        var views: [View] = []
        for (_, p) in spots {
            for yaw in WorldGenerator.walkYaws {
                views.append(View(position: SIMD3(p.x, 0, p.y), yaw: yaw * .pi / 180))
            }
        }
        if views.count > settings.maxViews { views = Array(views.prefix(settings.maxViews)) }
        var state = State(sourceID: scene.id, sourceName: scene.name, settings: settings, views: views, zone: zone,
                          leveling: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1).vector, fogColor: scene.fogColor ?? [0.8, 0.8, 0.8],
                          sceneKind: scene.sceneKind ?? "indoor")
        state.panorama = PanoramaLink(roam: roam, radius: radius)
        return state
    }

    /// Inizia un nuovo lavoro (sostituisce quello in sospeso).
    static func start(_ state: State) {
        discardPending()
        save(state)
    }

    // MARK: - Dati in memoria

    private(set) var state: State
    private let source: SavedScene
    private let w: Int
    private let f: Float          // focale delle viste (pixel)
    private let photoW: Int
    private let photoH: Int
    private let photoF: Float
    private let photoDepth: [Float]
    private let level: simd_quatf
    private let unlevel: simd_quatf
    private let s: Float

    /// Nuvola per la proiezione: posizione (mondo livellato, metri), colore, impronta (metri).
    private var positions: [SIMD3<Float>] = []
    private var colors: [SIMD3<UInt8>] = []
    private var footprints: [Float] = []
    /// Splat della foto livellati (per il salvataggio finale) e splat generati.
    private var basePoints: [EncodedSplatPoint] = []
    private var generatedPoints: [EncodedSplatPoint] = []
    /// v16: strato lontano della foto (livellato), salvato in fondo al mondo; non entra nelle viste.
    private var farPoints: [EncodedSplatPoint] = []
    private var voxels = Set<SIMD4<Int32>>()
    /// v17 (mondo generato): splat generati del panorama, panorama colore e raggio (0 = lontano).
    private var sceneGenerated: [EncodedSplatPoint] = []
    private var panoColor: [UInt8] = []
    private var panoRadius: [Float] = []
    private var isPanorama: Bool { state.panorama != nil }

    private var moebius: MoebiusInpainter?
    private var lama: LaMaInpainter?
    private var depthModel: DepthModel?
    private var inpainterName = "nessuno"

    init(state: State) throws {
        guard let source = SceneStore.list().first(where: { $0.id == state.sourceID }) else { throw WorldError.noBasis }
        self.state = state
        self.source = source
        w = state.settings.viewSize
        f = Float(w) / 2 / tan(state.settings.fovDegrees * .pi / 360)
        if state.panorama != nil {
            let count = WorldGenerator.panoWidth * WorldGenerator.panoHeight
            guard let pano = SceneStore.loadPanorama(state.sourceID, count: count) else { throw WorldError.noBasis }
            panoColor = pano.color
            panoRadius = pano.radius
            photoW = 1
            photoH = 1
            photoF = 1
            photoDepth = [0]
        } else {
            guard let basis = SceneStore.loadBasis(state.sourceID) else { throw WorldError.noBasis }
            photoW = basis.info.width
            photoH = basis.info.height
            photoF = basis.info.focal
            photoDepth = basis.depth
        }
        level = state.levelingQuat
        unlevel = level.inverse
        s = state.settings.worldScale
        try loadCloud()
    }

    private func loadCloud() throws {
        var points = try SceneStore.loadPoints(source)
        let rotation = simd_float3x3(level)
        let c0 = SplatPoint.Color.SH_C0
        let farCount = min(max(source.farCount ?? 0, 0), points.count)
        for point in points.suffix(farCount) {
            let cov = rotation * point.covarianceMatrix * rotation.transpose
            farPoints.append(EncodedSplatPoint(position: level.act(point.positionVector), colorSH0: point.sh0,
                                               opacity: point.opacityValue, covariance: cov))
        }
        points.removeLast(farCount)
        if isPanorama {
            // Mondo generato: già livellato; [foto][generati del panorama]; impronta dalla covarianza.
            let generated = min(max(source.generatedCount ?? 0, 0), points.count)
            let known = points.count - generated
            for (k, point) in points.enumerated() {
                if k < known { basePoints.append(point) } else { sceneGenerated.append(point) }
                let world = point.positionVector / s
                guard simd_length(world) > 0.05 else { continue }
                positions.append(world)
                colors.append(Self.color(point.sh0, c0))
                let cov = point.covarianceMatrix
                let trace = cov[0, 0] + cov[1, 1] + cov[2, 2]
                footprints.append((max(trace, 0) / 2.09).squareRoot() / (Self.discRadius * s))
            }
            points = []
        }
        basePoints.reserveCapacity(points.count)
        positions.reserveCapacity(points.count)
        colors.reserveCapacity(points.count)
        footprints.reserveCapacity(points.count)
        for point in points {
            let camera = point.positionVector / s
            let world = level.act(camera)
            let cov = rotation * point.covarianceMatrix * rotation.transpose
            basePoints.append(EncodedSplatPoint(position: world * s, colorSH0: point.sh0,
                                                opacity: point.opacityValue, covariance: cov))
            let depth = -camera.z
            guard depth > 0.05 else { continue }
            positions.append(world)
            colors.append(Self.color(point.sh0, c0))
            footprints.append(depth / photoF)
        }
        // Splat già generati (ripresa).
        if let data = try? Data(contentsOf: Self.generatedURL) {
            let stride = MemoryLayout<EncodedSplatPoint>.stride
            let count = data.count / stride
            let generated: [EncodedSplatPoint] = data.withUnsafeBytes { raw in
                Array(UnsafeBufferPointer(start: raw.baseAddress?.assumingMemoryBound(to: EncodedSplatPoint.self), count: count))
            }
            for point in generated {
                generatedPoints.append(point)
                positions.append(point.positionVector / s)
                colors.append(Self.color(point.sh0, c0))
                let cov = point.covarianceMatrix
                let trace = cov[0, 0] + cov[1, 1] + cov[2, 2]
                footprints.append((max(trace, 0) / 2.09).squareRoot() / (Self.discRadius * s))
            }
        }
        for i in positions.indices { _ = insertVoxel(positions[i], footprint: footprints[i]) }
    }

    private static func color(_ sh0: SIMD3<Float>, _ c0: Float) -> SIMD3<UInt8> {
        let c = simd_clamp(sh0 * c0 + 0.5, SIMD3(repeating: 0), SIMD3(repeating: 1)) * 255
        return SIMD3(UInt8(c.x.rounded()), UInt8(c.y.rounded()), UInt8(c.z.rounded()))
    }

    // MARK: - Voxel anti-doppioni (SceneFusion, a più livelli)

    private static let baseVoxel: Float = 0.002

    private func voxelLevel(_ footprint: Float) -> Int32 {
        Int32(max(0, ceil(log2(max(footprint, Self.baseVoxel) / Self.baseVoxel))))
    }

    private func voxelKey(_ p: SIMD3<Float>, level: Int32) -> SIMD4<Int32> {
        let size = Self.baseVoxel * Float(1 << Int(level))
        return SIMD4(level, Int32((p.x / size).rounded(.down)), Int32((p.y / size).rounded(.down)),
                     Int32((p.z / size).rounded(.down)))
    }

    /// true se libero: nessuna cella occupata al proprio livello o a uno più grosso.
    private func voxelFree(_ p: SIMD3<Float>, footprint: Float) -> Bool {
        let start = voxelLevel(footprint)
        for level in start..<20 where voxels.contains(voxelKey(p, level: level)) { return false }
        return true
    }

    @discardableResult
    private func insertVoxel(_ p: SIMD3<Float>, footprint: Float) -> Bool {
        voxels.insert(voxelKey(p, level: voxelLevel(footprint))).inserted
    }

    // MARK: - Esecuzione

    struct Progress {
        var view: Int
        var total: Int
        var phase: Phase
        var secondsPerView: Double
    }

    /// Elabora le viste rimaste. `pause` viene interrogato tra le fasi (app in background: si aspetta);
    /// `cancel` interrompe (il mondo parziale si salva comunque). Restituisce la scena salvata.
    func run(progress: @escaping (Progress) -> Void,
             pause: @escaping () -> Bool,
             cancel: @escaping () -> Bool) throws -> SavedScene {
        let total = state.views.count
        guard total > 0 || isPanorama else { throw WorldError.noViews }
        if total == 0 { return try finish() }
        prepareModels()
        var lastSecondsPerView = UserDefaults.standard.double(forKey: "world.secondsPerView")
        if lastSecondsPerView <= 0 { lastSecondsPerView = 15 }

        func checkpoint(_ phase: Phase) throws {
            progress(Progress(view: state.next + 1, total: total, phase: phase, secondsPerView: lastSecondsPerView))
            while pause() && !cancel() { Thread.sleep(forTimeInterval: 0.5) }
            if cancel() { throw WorldError.cancelled }
        }

        do {
            while state.next < total {
                let start = Date()
                try processView(state.views[state.next], checkpoint: checkpoint)
                let seconds = Date().timeIntervalSince(start)
                state.seconds += seconds
                state.next += 1
                state.peakMB = max(state.peakMB, MoebiusInpainter.footprintMB())
                lastSecondsPerView = state.seconds / Double(max(1, state.next))
                UserDefaults.standard.set(lastSecondsPerView, forKey: "world.secondsPerView")
                Self.save(state)
            }
        } catch WorldError.cancelled {
            state.stoppedEarly = true
            state.notes.append("annullato dopo \(state.next) viste")
        } catch let error as MoebiusInpainter.MoebiusFillError {
            if case .lowMemory = error {
                state.stoppedEarly = true
                state.notes.append("memoria insufficiente: mondo parziale (\(state.next) viste)")
            } else {
                throw error
            }
        }
        moebius?.unload()
        moebius = nil
        return try finish()
    }

    private func prepareModels() {
        let variant = MoebiusVariant(rawValue: state.settings.variant) ?? .ftPlaces2
        if variant.isInstalled {
            do {
                moebius = try MoebiusInpainter.load(variant: variant, steps: 8, guidance: 2, seed: 0)
                inpainterName = "Moebius"
            } catch {
                state.notes.append("Moebius non caricato (\(error.localizedDescription)): LaMa")
            }
        } else {
            state.notes.append("Moebius non scaricato: LaMa")
        }
        if moebius == nil {
            lama = try? LaMaInpainter.load()
            inpainterName = lama == nil ? "push-pull" : "LaMa"
            if lama == nil { state.notes.append("LaMa non disponibile: colori push-pull") }
        }
        depthModel = try? DepthModel.load()
        if depthModel == nil { state.notes.append("Depth Anything non caricato") }
    }

    /// Una vista: proiezione, buchi, riempimento, profondità, sollevamento.
    private func processView(_ view: View, checkpoint: (Phase) throws -> Void) throws {
        try checkpoint(.project)
        let rotation = simd_quatf(angle: view.yaw, axis: SIMD3(0, 1, 0))   // mondo <- vista
        let toView = rotation.inverse
        var (rgba, depth) = projectPoints(rotation: toView, origin: view.position)
        closePinholes(&rgba, &depth)
        let holes = classifyHoles(depth: depth, rotation: rotation, origin: view.position)
        let n = w * w
        var hole = [Bool](repeating: false, count: n)
        var known = [Bool](repeating: false, count: n)
        var open = 0
        for i in 0..<n {
            let label = Int(holes.labels[i])
            known[i] = depth[i] > 0
            if label > 0 {
                if holes.closed[label] { hole[i] = true } else { open += 1 }
            }
        }
        let closedCount = hole.reduce(0) { $0 + ($1 ? 1 : 0) }
        state.fogSum += Double(open) / Double(n)
        state.fogViews += 1
        state.closedPixels += closedCount
        guard closedCount > 0 else { return }

        // Colori: le fessure minuscole ricevono il push-pull dei vicini, poi il modello sui buchi chiusi.
        try checkpoint(.fill)
        var input = rgba
        fillUnknownColors(&input, known: known)
        let modelMask = InpaintCrops.dilate(hole, width: w, height: w, steps: 3)
        var result = input
        let crop = InpaintCrops.Crop(x0: 0, y0: 0, x1: w, y1: w)
        var painted = false
        if let moebius {
            do {
                try moebius.fill(crop: crop, source: input, into: &result, width: w, height: w,
                                 mask: modelMask, modelMask: modelMask)
                painted = true
            } catch let error as MoebiusInpainter.MoebiusFillError {
                throw error
            } catch {
                state.notes.append("Moebius non riuscito su una vista: \(error.localizedDescription)")
                result = input
            }
        }
        if !painted, lama == nil, moebius != nil { lama = try? LaMaInpainter.load() }
        if !painted, let lama {
            if (try? lama.fill(crop: crop, source: input, into: &result, width: w, height: w,
                               mask: modelMask, modelMask: modelMask)) != nil { painted = true }
        }
        if !painted { result = input }
        if painted {
            correctColors(&result, original: input, hole: hole, modelMask: modelMask, known: known)
        }
        // Fuori dai buchi restano i colori proiettati.
        for i in 0..<n where !hole[i] {
            result[i * 4] = input[i * 4]
            result[i * 4 + 1] = input[i * 4 + 1]
            result[i * 4 + 2] = input[i * 4 + 2]
        }

        // Profondità: due fasce 512×384 (in alto e in basso), allineate a parte.
        try checkpoint(.depth)
        guard let zfill = fillDepth(rgba: result, depth: depth, known: known, hole: hole, modelMask: modelMask) else {
            state.discarded += 1
            return
        }

        // Sollevamento.
        try checkpoint(.merge)
        let lifted = lift(view: view, rotation: rotation, rgba: result, hole: hole, zfill: zfill)
        state.filledPixels += lifted.attempted
        if !lifted.points.isEmpty {
            appendGenerated(lifted.points)
            state.generated += lifted.points.count
        }
    }

    // MARK: Proiezione in avanti (tools/world_test.py project_points)

    /// z-buffer di dischi di raggio 0,75 × impronta (pixel della vista, al massimo 12):
    /// colore RGBA e profondità lungo l'asse della vista (0 = scoperto).
    private func projectPoints(rotation toView: simd_quatf, origin: SIMD3<Float>) -> ([UInt8], [Float]) {
        let n = w * w
        var depth = [Float](repeating: .greatestFiniteMagnitude, count: n)
        var index = [Int32](repeating: -1, count: n)
        let half = Float(w) / 2
        let m = simd_float3x3(toView)
        let maxR: Float = 12
        for k in positions.indices {
            let pc = m * (positions[k] - origin)
            let zc = -pc.z
            guard zc > 0.05 else { continue }
            let u = f * pc.x / zc + half
            let v = -f * pc.y / zc + half
            let radius = min(max(0.75 * footprints[k] * f / zc, 0.5), maxR)
            guard u > -radius, u < Float(w) + radius, v > -radius, v < Float(w) + radius else { continue }
            let r = Int(radius.rounded(.up))
            let ui = Int(u.rounded(.down)), vi = Int(v.rounded(.down))
            let r2 = radius * radius
            for py in max(0, vi - r)...min(w - 1, vi + r) {
                let dy = Float(py) + 0.5 - v
                for px in max(0, ui - r)...min(w - 1, ui + r) {
                    let dx = Float(px) + 0.5 - u
                    guard dx * dx + dy * dy <= r2 else { continue }
                    let i = py * w + px
                    if zc < depth[i] {
                        depth[i] = zc
                        index[i] = Int32(k)
                    }
                }
            }
        }
        var rgba = [UInt8](repeating: 0, count: n * 4)
        // v17: pixel scoperti che guardano lo strato lontano del panorama (sola rotazione) = coperti.
        let toWorld = simd_float3x3(toView.inverse)
        let pw = WorldGenerator.panoWidth, ph = WorldGenerator.panoHeight
        for i in 0..<n {
            if index[i] < 0 && isPanorama {
                let d = toWorld * SIMD3<Float>((Float(i % w) + 0.5 - half) / f, -(Float(i / w) + 0.5 - half) / f, -1)
                let u = simd_normalize(d)
                let px = (0.5 - atan2(-u.x, -u.z) / (2 * .pi)) * Float(pw) - 0.5
                let py = (0.5 - asin(min(max(u.y, -1), 1)) / .pi) * Float(ph) - 0.5
                let p = min(max(Int(py.rounded()), 0), ph - 1) * pw + ((Int(px.rounded()) % pw) + pw) % pw
                if panoRadius[p] == 0 {
                    depth[i] = WorldGenerator.farMark
                    rgba[i * 4] = panoColor[p * 3]
                    rgba[i * 4 + 1] = panoColor[p * 3 + 1]
                    rgba[i * 4 + 2] = panoColor[p * 3 + 2]
                    rgba[i * 4 + 3] = 255
                    continue
                }
            }
            if index[i] >= 0 {
                let c = colors[Int(index[i])]
                rgba[i * 4] = c.x
                rgba[i * 4 + 1] = c.y
                rgba[i * 4 + 2] = c.z
            } else {
                depth[i] = 0
            }
            rgba[i * 4 + 3] = 255
        }
        return (rgba, depth)
    }

    /// Fessure: un pixel scoperto con almeno 5 vicini (su 8) coperti prende il vicino più vicino (2 giri).
    private func closePinholes(_ rgba: inout [UInt8], _ depth: inout [Float]) {
        for _ in 0..<2 {
            let d0 = depth
            let c0 = rgba
            var changed = false
            for y in 0..<w {
                for x in 0..<w where d0[y * w + x] == 0 {
                    var covered = 0
                    var best = Float.greatestFiniteMagnitude
                    var from = -1
                    for dy in -1...1 {
                        for dx in -1...1 where dx != 0 || dy != 0 {
                            let xx = x + dx, yy = y + dy
                            guard xx >= 0, xx < w, yy >= 0, yy < w else { continue }
                            let d = d0[yy * w + xx]
                            guard d > 0 else { continue }
                            covered += 1
                            if d < best { best = d; from = yy * w + xx }
                        }
                    }
                    guard covered >= 5, from >= 0 else { continue }
                    let i = y * w + x
                    depth[i] = best
                    rgba[i * 4] = c0[from * 4]
                    rgba[i * 4 + 1] = c0[from * 4 + 1]
                    rgba[i * 4 + 2] = c0[from * 4 + 2]
                    changed = true
                }
            }
            if !changed { break }
        }
    }

    // MARK: Buchi chiusi/aperti (tools/world_test.py classify_holes)

    struct Holes {
        var labels: [Int32]
        var closed: [Bool]
    }

    /// Componenti 4-connesse scoperte; più piccole dello 0,05% della vista = fessure (contano come
    /// coperte). CHIUSO se ≥ 70% del contorno tocca pixel noti (il bordo dell'immagine conta come
    /// non noto) e i pixel del buco, con la profondità push-pull dell'intorno, cadono nella foto
    /// originale (tolleranza 1%).
    private func classifyHoles(depth: [Float], rotation: simd_quatf, origin: SIMD3<Float>) -> Holes {
        let n = w * w
        var labels = [Int32](repeating: 0, count: n)
        var sizes: [Int] = [0]
        var stack: [Int] = []
        for startIndex in 0..<n where depth[startIndex] == 0 && labels[startIndex] == 0 {
            let label = Int32(sizes.count)
            labels[startIndex] = label
            stack.append(startIndex)
            var size = 0
            while let p = stack.popLast() {
                size += 1
                let x = p % w, y = p / w
                for (q, ok) in [(p - 1, x > 0), (p + 1, x < w - 1), (p - w, y > 0), (p + w, y < w - 1)] where ok {
                    if depth[q] == 0 && labels[q] == 0 {
                        labels[q] = label
                        stack.append(q)
                    }
                }
            }
            sizes.append(size)
        }
        let count = sizes.count
        guard count > 1 else { return Holes(labels: labels, closed: [false]) }
        let tinyLimit = Int(Self.minHole * Float(n))
        var tiny = sizes.map { $0 < tinyLimit }
        tiny[0] = false
        for i in 0..<n where labels[i] > 0 && tiny[Int(labels[i])] { labels[i] = 0 }

        // Contorno: contatti con pixel noti (coperti o fessure) e con il bordo dell'immagine.
        var known = [Int](repeating: 0, count: count)
        var border = [Int](repeating: 0, count: count)
        for p in 0..<n where labels[p] > 0 {
            let label = Int(labels[p])
            let x = p % w, y = p / w
            for (q, inside) in [(p - 1, x > 0), (p + 1, x < w - 1), (p - w, y > 0), (p + w, y < w - 1)] {
                if !inside { border[label] += 1 } else if labels[q] == 0 { known[label] += 1 }
            }
        }

        // Fuori dalla foto? Profondità del buco = push-pull della disparità nota.
        var value = [Float](repeating: 0, count: n)
        var weight = [Float](repeating: 0, count: n)
        for i in 0..<n where depth[i] > 0 {
            value[i] = 1 / depth[i]
            weight[i] = 1
        }
        let disparity = DepthSplats.pushPull(value, weight, width: w, height: w)
        var outside = [Int](repeating: 0, count: count)
        let half = Float(w) / 2
        let viewToWorld = simd_float3x3(rotation)
        let worldToCamera = simd_float3x3(unlevel)
        for p in 0..<n where labels[p] > 0 {
            let z = 1 / max(disparity[p], 1e-6)
            let x = p % w, y = p / w
            let pc = SIMD3<Float>((Float(x) + 0.5 - half) / f * z, -(Float(y) + 0.5 - half) / f * z, -z)
            let world = viewToWorld * pc + origin
            if !isPanorama && !insidePhoto(worldToCamera * world) { outside[Int(labels[p])] += 1 }
        }
        var closed = [Bool](repeating: false, count: count)
        for label in 1..<count where !tiny[label] {
            let ratio = Float(known[label]) / Float(max(known[label] + border[label], 1))
            closed[label] = ratio >= Self.closedRatio
                && Float(outside[label]) <= Self.outsideTolerance * Float(max(sizes[label], 1))
        }
        return Holes(labels: labels, closed: closed)
    }

    /// Punto (camera della foto, metri) dentro l'inquadratura della foto.
    private func insidePhoto(_ pc: SIMD3<Float>) -> Bool {
        let zc = -pc.z
        guard zc > 0.05 else { return false }
        let u = photoF * pc.x / zc + Float(photoW) / 2
        let v = -photoF * pc.y / zc + Float(photoH) / 2
        return u >= 0 && u < Float(photoW) && v >= 0 && v < Float(photoH)
    }

    // MARK: Colori

    /// Pixel senza colore (fessure): push-pull dei colori noti, per non dare nero al modello.
    private func fillUnknownColors(_ rgba: inout [UInt8], known: [Bool]) {
        let n = w * w
        var weight = [Float](repeating: 0, count: n)
        for i in 0..<n where known[i] { weight[i] = 1 }
        for channel in 0..<3 {
            var value = [Float](repeating: 0, count: n)
            for i in 0..<n where known[i] { value[i] = Float(rgba[i * 4 + channel]) }
            let filled = DepthSplats.pushPull(value, weight, width: w, height: w)
            for i in 0..<n where !known[i] { rgba[i * 4 + channel] = UInt8(min(max(filled[i], 0), 255)) }
        }
    }

    /// Guadagno e offset per canale: colori del modello sull'anello noto (3 px attorno ai buchi) contro i
    /// colori proiettati, minimi quadrati robusti; applicati ai pixel dei buchi.
    private func correctColors(_ result: inout [UInt8], original: [UInt8], hole: [Bool], modelMask: [Bool], known: [Bool]) {
        let n = w * w
        for channel in 0..<3 {
            var xs: [Float] = []
            var ys: [Float] = []
            for i in 0..<n where modelMask[i] && !hole[i] && known[i] {
                xs.append(Float(result[i * 4 + channel]))
                ys.append(Float(original[i * 4 + channel]))
            }
            guard xs.count >= 20 else { continue }
            let fit = DepthSplats.robustAffine(x: xs, y: ys, fixedScale: nil)
            guard fit.s > 0 else { continue }
            for i in 0..<n where hole[i] {
                let v = fit.s * Float(result[i * 4 + channel]) + fit.o
                result[i * 4 + channel] = UInt8(min(max(v, 0), 255))
            }
        }
    }

    // MARK: Profondità (due fasce)

    /// Depth Anything sulle fasce 512×384 in alto (righe 0–383) e in basso (128–511): per ogni fascia
    /// scala e offset in disparità sui pixel noti (fuori dalla maschera), residuo > 8% o < 200 punti ->
    /// fascia scartata; poi per ogni buco (nella metà di competenza) solo l'offset sull'anello di 4 px.
    /// nil se nessuna fascia è valida (vista scartata).
    private func fillDepth(rgba: [UInt8], depth: [Float], known: [Bool], hole: [Bool], modelMask: [Bool]) -> [Float]? {
        guard let depthModel else { return nil }
        let n = w * w
        let bandHeight = w * 3 / 4
        var zfill = [Float](repeating: 0, count: n)
        var anyBand = false
        for b0 in [0, w - bandHeight] {
            guard let image = Self.makeImage(rgba: rgba, width: w, rowStart: b0, rows: bandHeight),
                  let map = try? depthModel.predict(image) else { continue }
            let est = DepthSplats.sample(map, width: w, height: bandHeight)
            var xs: [Float] = []
            var ys: [Float] = []
            for y in b0..<(b0 + bandHeight) {
                for x in 0..<w {
                    let i = y * w + x
                    let e = est[(y - b0) * w + x]
                    guard known[i], !modelMask[i], e.isFinite, depth[i] < WorldGenerator.farMark else { continue }
                    xs.append(e)
                    ys.append(1 / depth[i])
                }
            }
            let fit = DepthSplats.robustAffine(x: xs, y: ys, fixedScale: nil)
            guard fit.used >= Self.minKnown, fit.residual <= Self.maxResidual, fit.s > 0 else { continue }
            anyBand = true

            // Buchi della metà di competenza e anello di 4 px (BFS dal buco), etichettati per buco.
            let rows = b0 == 0 ? 0..<(w / 2) : (w / 2)..<w
            var label = [Int32](repeating: -1, count: n)
            var components = 0
            var stack: [Int] = []
            for y in rows {
                for x in 0..<w where hole[y * w + x] && label[y * w + x] < 0 {
                    let startIndex = y * w + x
                    label[startIndex] = Int32(components)
                    stack.append(startIndex)
                    while let p = stack.popLast() {
                        let px = p % w, py = p / w
                        for (q, ok) in [(p - 1, px > 0), (p + 1, px < w - 1), (p - w, py > rows.lowerBound),
                                        (p + w, py < rows.upperBound - 1)] where ok {
                            if hole[q] && label[q] < 0 { label[q] = Int32(components); stack.append(q) }
                        }
                    }
                    components += 1
                }
            }
            guard components > 0 else { continue }
            var ringOwner = [Int32](repeating: -1, count: n)
            var ringDistance = [Int32](repeating: 0, count: n)
            var queue: [Int] = []
            for i in 0..<n where label[i] >= 0 { queue.append(i) }
            var head = 0
            while head < queue.count {
                let p = queue[head]
                head += 1
                let owner = label[p] >= 0 ? label[p] : ringOwner[p]
                guard ringDistance[p] < 4 else { continue }
                let px = p % w, py = p / w
                for (q, ok) in [(p - 1, px > 0), (p + 1, px < w - 1), (p - w, py > 0), (p + w, py < w - 1)] where ok {
                    guard label[q] < 0, ringOwner[q] < 0, !hole[q] else { continue }
                    ringOwner[q] = owner
                    ringDistance[q] = ringDistance[p] + 1
                    queue.append(q)
                }
            }
            var rx = [[Float]](repeating: [], count: components)
            var ry = [[Float]](repeating: [], count: components)
            for y in b0..<(b0 + bandHeight) {
                for x in 0..<w {
                    let i = y * w + x
                    let owner = ringOwner[i]
                    let e = est[(y - b0) * w + x]
                    guard owner >= 0, known[i], e.isFinite, depth[i] < WorldGenerator.farMark else { continue }
                    rx[Int(owner)].append(e)
                    ry[Int(owner)].append(1 / depth[i])
                }
            }
            var offsets = [Float](repeating: fit.o, count: components)
            for c in 0..<components where rx[c].count >= Self.minRing {
                let local = DepthSplats.robustAffine(x: rx[c], y: ry[c], fixedScale: fit.s)
                if local.used >= Self.minRing && local.residual <= Self.maxResidual { offsets[c] = local.o }
            }
            for y in rows {
                for x in 0..<w {
                    let i = y * w + x
                    guard label[i] >= 0 else { continue }
                    let e = est[(y - b0) * w + x]
                    guard e.isFinite else { continue }
                    let disparity = fit.s * e + offsets[Int(label[i])]
                    if disparity > 1e-6 { zfill[i] = 1 / disparity }
                }
            }
        }
        return anyBand ? zfill : nil
    }

    private static func makeImage(rgba: [UInt8], width: Int, rowStart: Int, rows: Int) -> CGImage? {
        var data = Array(rgba[(rowStart * width * 4)..<((rowStart + rows) * width * 4)])
        return data.withUnsafeMutableBytes { raw -> CGImage? in
            guard let context = CGContext(data: raw.baseAddress, width: width, height: rows, bitsPerComponent: 8,
                                          bytesPerRow: width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
            return context.makeImage()
        }
    }

    // MARK: Sollevamento

    /// Pixel riempiti -> splat (dischi rivolti alla vista). Solo dentro la foto e dietro le superfici
    /// viste dalla foto sotto il disco (finestra di raggio sigma): fino al 5% davanti si spinge indietro
    /// lungo il raggio della foto (1% dietro), oltre si scarta. Voxel anti-doppioni.
    private func lift(view: View, rotation: simd_quatf, rgba: [UInt8], hole: [Bool], zfill: [Float])
        -> (points: [EncodedSplatPoint], attempted: Int) {
        let half = Float(w) / 2
        let viewToWorld = simd_float3x3(rotation)
        let worldToCamera = simd_float3x3(unlevel)
        let c0 = SplatPoint.Color.SH_C0
        let magenta = SIMD3<Float>(1, 0, 1)
        var out: [EncodedSplatPoint] = []
        var attempted = 0
        for y in 0..<w {
            for x in 0..<w {
                let i = y * w + x
                guard hole[i], zfill[i] > 0 else { continue }
                attempted += 1
                let zl = zfill[i]
                let pv = SIMD3<Float>((Float(x) + 0.5 - half) / f * zl, -(Float(y) + 0.5 - half) / f * zl, -zl)
                let footprint = zl / f
                if isPanorama {
                    // v17: dietro la superficie del panorama vista dal centro (finestra di raggio sigma).
                    var world = viewToWorld * pv + view.position
                    let rc = simd_length(world)
                    guard rc > 0.05 else { continue }
                    let pw = WorldGenerator.panoWidth, ph = WorldGenerator.panoHeight
                    let u = simd_normalize(world)
                    let yawU: Float = atan2(-u.x, -u.z)
                    let pitchU: Float = asin(min(max(u.y, -1), 1))
                    let fx: Float = (0.5 - yawU / (2 * Float.pi)) * Float(pw) - 0.5
                    let fy: Float = (0.5 - pitchU / Float.pi) * Float(ph) - 0.5
                    let px = Int(fx.rounded())
                    let py = Int(fy.rounded())
                    let sigma = Self.discRadius * footprint * Float(ph) / .pi / rc
                    let r = min(max(Int(sigma.rounded(.up)), 1), 8)
                    var zmax: Float = 0
                    for yy in max(0, py - r)...min(ph - 1, max(0, py + r)) {
                        for xx in (px - r)...(px + r) {
                            let zp = panoRadius[yy * pw + ((xx % pw) + pw) % pw]
                            zmax = max(zmax, zp > 0 ? zp : .greatestFiniteMagnitude)
                        }
                    }
                    guard rc >= 0.95 * zmax else { continue }
                    world *= max(1, 1.01 * zmax / rc)
                    guard voxelFree(world, footprint: footprint) else { continue }
                    insertVoxel(world, footprint: footprint)
                    let color = state.settings.highlight ? magenta
                        : SIMD3<Float>(Float(rgba[i * 4]), Float(rgba[i * 4 + 1]), Float(rgba[i * 4 + 2])) / 255
                    let radius = Self.discRadius * footprint * s
                    out.append(EncodedSplatPoint(position: world * s, colorSH0: (color - 0.5) / c0, opacity: 0.98,
                                                 scale: SIMD3(radius, radius, radius * 0.3), rotation: rotation))
                    positions.append(world)
                    colors.append(SIMD3(rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2]))
                    footprints.append(footprint)
                    continue
                }
                var pc = worldToCamera * (viewToWorld * pv + view.position)
                var zc = -pc.z
                guard zc > 0.05 else { continue }
                let u = photoF * pc.x / zc + Float(photoW) / 2
                let v = -photoF * pc.y / zc + Float(photoH) / 2
                guard u >= 0, u < Float(photoW), v >= 0, v < Float(photoH) else { continue }
                let sigma = Self.discRadius * footprint * photoF / zc
                let r = min(max(Int(sigma.rounded(.up)), 1), 8)
                let ui = Int(u), vi = Int(v)
                var zmax: Float = 0
                for yy in max(0, vi - r)...min(photoH - 1, vi + r) {
                    for xx in max(0, ui - r)...min(photoW - 1, ui + r) {
                        // v16: 0 = strato lontano (cielo, montagne): infinitamente lontano, niente davanti.
                        let zp = photoDepth[yy * photoW + xx]
                        zmax = max(zmax, zp > 0 ? zp : .greatestFiniteMagnitude)
                    }
                }
                guard zc >= 0.95 * zmax else { continue }
                let push = max(1, 1.01 * zmax / zc)
                pc *= push
                zc *= push
                let world = level.act(pc)
                guard voxelFree(world, footprint: footprint) else { continue }
                insertVoxel(world, footprint: footprint)
                let color = state.settings.highlight ? magenta
                    : SIMD3<Float>(Float(rgba[i * 4]), Float(rgba[i * 4 + 1]), Float(rgba[i * 4 + 2])) / 255
                let radius = Self.discRadius * footprint * s
                out.append(EncodedSplatPoint(position: world * s,
                                             colorSH0: (color - 0.5) / c0,
                                             opacity: 0.98,
                                             scale: SIMD3(radius, radius, radius * 0.3),
                                             rotation: rotation))
                positions.append(world)
                colors.append(SIMD3(rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2]))
                footprints.append(footprint)
            }
        }
        return (out, attempted)
    }

    private func appendGenerated(_ points: [EncodedSplatPoint]) {
        generatedPoints.append(contentsOf: points)
        let data = points.withUnsafeBufferPointer { Data(buffer: $0) }
        let url = Self.generatedURL
        if let handle = try? FileHandle(forWritingTo: url) {
            handle.seekToEndOfFile()
            handle.write(data)
            try? handle.close()
        } else {
            try? data.write(to: url, options: .atomic)
        }
    }

    // MARK: - Fine: salvataggio del mondo

    private func finish() throws -> SavedScene {
        if isPanorama {
            // v17: aggiorna la scena generata: [foto][generati del panorama + camminata][lontani].
            var meta = source
            let generated = sceneGenerated + generatedPoints
            meta = SavedScene(id: source.id, name: source.name, date: source.date,
                              splatCount: basePoints.count + generated.count + farPoints.count,
                              isSpatial: source.isSpatial, baselineMeters: source.baselineMeters,
                              fogColor: source.fogColor, fogDistance: source.fogDistance, isWorld: true,
                              hasBasis: false, sceneKind: source.sceneKind, farCount: farPoints.count,
                              generatedCount: generated.count, source: source.source, photoID: source.photoID,
                              seed: source.seed, roam: source.roam)
            try basePoints.withUnsafeBufferPointer { base in
                try (generated + farPoints).withUnsafeBufferPointer { extra in
                    try SceneStore.save(points: base, extra: extra, meta: meta)
                }
            }
            if !state.zone.cells.isEmpty { try SceneStore.saveZone(state.zone, for: meta.id) }
            Self.save(state)
            return meta
        }
        let formatter = DateFormatter()
        formatter.dateStyle = .short
        formatter.timeStyle = .short
        let kind = DepthSplats.Scene(rawValue: state.sceneKind) ?? .mixed
        let meta = SavedScene(id: UUID(),
                              name: "Mondo – \(formatter.string(from: Date()))",
                              date: Date(),
                              splatCount: basePoints.count + generatedPoints.count + farPoints.count,
                              isSpatial: source.isSpatial,
                              baselineMeters: source.baselineMeters,
                              fogColor: state.fogColor,
                              fogDistance: Self.fogDistance(kind),
                              isWorld: true,
                              hasBasis: false,
                              sceneKind: state.sceneKind,
                              farCount: farPoints.count,
                              generatedCount: generatedPoints.count,
                              source: SavedScene.Kind.world.rawValue)
        // v16: [noti][generati][lontani]: solo i generati hanno la nebbia a distanza.
        try basePoints.withUnsafeBufferPointer { base in
            try (generatedPoints + farPoints).withUnsafeBufferPointer { extra in
                try SceneStore.save(points: base, extra: extra, meta: meta)
            }
        }
        let thumbnail = SceneStore.thumbnailURL(source.id)
        if FileManager.default.fileExists(atPath: thumbnail.path) {
            try? FileManager.default.copyItem(at: thumbnail, to: SceneStore.thumbnailURL(meta.id))
        }
        try SceneStore.saveZone(state.zone, for: meta.id)
        Self.save(state)
        return meta
    }

    /// Distanza D della nebbia (v16: solo sugli splat generati): Interno 8 m, Misto 20 m, Esterno 40 m,
    /// Paesaggio 60 m.
    static func fogDistance(_ scene: DepthSplats.Scene) -> Float {
        switch scene {
        case .indoor: return 8
        case .mixed: return 20
        case .outdoor: return 40
        case .landscape: return 60
        }
    }

    /// "Mondo: N viste (S scartate), zona A m², buchi chiusi riempiti X%, nebbia Y% delle direzioni,
    /// splat T; tempi a s/vista, totale c min; memoria di picco M MB" + inpainter e note.
    func summary(totalSplats: Int) -> String {
        let done = state.next
        let filled = state.closedPixels > 0 ? 100 * Double(state.filledPixels) / Double(state.closedPixels) : 100
        let fog = state.fogViews > 0 ? 100 * state.fogSum / Double(state.fogViews) : 0
        var text = String(format: "Mondo: %ld viste (%ld scartate), zona %.1f m², buchi chiusi riempiti %.0f%%, nebbia %.0f%% delle direzioni, splat %ld (generati %ld); tempi %.1f s/vista, totale %.1f min; memoria di picco %ld MB. Riempimento: %@.",
                          done, state.discarded, state.zone.area, filled, fog, totalSplats, state.generated,
                          state.seconds / Double(max(done, 1)), state.seconds / 60, state.peakMB, inpainterName)
        if state.zone.fallback { text += " Pavimento non trovato: zona = disco davanti al punto di scatto." }
        if !state.notes.isEmpty { text += " Note: " + state.notes.joined(separator: "; ") + "." }
        return text
    }
}
