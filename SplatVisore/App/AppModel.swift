import Foundation
import Metal
import MetalSplatter
import simd
import SplatIO
import SwiftUI
import UIKit

/// Scena pronta da mostrare nel visore.
struct LoadedScene: Identifiable {
    let id = UUID()
    let name: String
    let splats: MetalBuffer<EncodedSplatPoint>
    /// v15: nebbia (colore dove non c'è niente, distanza nei mondi) e zona percorribile dei mondi.
    var fog: StereoRenderer.Fog? = nil
    var zone: WalkZone? = nil
    /// v16: splat generati (i soli con la nebbia a distanza) e strato lontano (sola rotazione).
    var generated: MetalBuffer<EncodedSplatPoint>? = nil
    var far: MetalBuffer<EncodedSplatPoint>? = nil
    /// v16: miniatura dal primo fotogramma, per le scene che non ne hanno una.
    var onSnapshot: ((CGImage) -> Void)? = nil
}

/// Pausa e annullamento di "Crea mondo", letti dal calcolo in background.
final class WorldControl: @unchecked Sendable {
    private let lock = NSLock()
    private var paused = false
    private var cancelled = false

    var pause: Bool {
        get { lock.lock(); defer { lock.unlock() }; return paused }
        set { lock.lock(); paused = newValue; lock.unlock() }
    }

    var cancel: Bool {
        get { lock.lock(); defer { lock.unlock() }; return cancelled }
        set { lock.lock(); cancelled = newValue; lock.unlock() }
    }
}

/// Come ricostruire la scena da una foto.
enum ReconMethod: String, CaseIterable, Identifiable {
    /// Depth Anything V2 Small (Apache 2.0): leggero, incluso nell'app, usabile in un'app in vendita.
    case depth
    /// SHARP di Apple: qualità migliore, ma licenza di sola ricerca e modello da scaricare.
    case sharp

    var id: String { rawValue }

    var label: String {
        switch self {
        case .depth: return "Profondità (veloce)"
        case .sharp: return "SHARP (solo ricerca)"
        }
    }
}

/// v16: "Ambiente" scelto nella schermata della foto (chiave "depthScene"; "mixed" della v15 -> Auto).
enum Ambient: String, CaseIterable, Identifiable {
    case auto, indoor, outdoor, landscape

    var id: String { rawValue }

    var label: String {
        switch self {
        case .auto: return "Auto"
        case .indoor: return "Interno"
        case .outdoor: return "Esterno"
        case .landscape: return "Paesaggio"
        }
    }

    var hint: String {
        switch self {
        case .auto: return "Sceglie da sola guardando cielo e distanze."
        case .indoor: return "Stanze e spazi chiusi, fino a 6 m."
        case .outdoor: return "Strade e giardini fino a 50 m; il cielo resta sullo sfondo."
        case .landscape: return "Montagne e orizzonte: fino a 200 m, il resto resta fermo sullo sfondo."
        }
    }

    var scene: DepthSplats.Scene? {
        switch self {
        case .auto: return nil
        case .indoor: return .indoor
        case .outdoor: return .outdoor
        case .landscape: return .landscape
        }
    }
}

/// v16: un passo del lavoro mostrato nella schermata di avanzamento.
struct JobStep: Identifiable {
    enum State { case pending, running, done }
    let id: String
    var name: String
    var state: State = .pending
    var started: Date?
    var seconds: Double?
    /// "k di N" (viste del mondo, scatti della cattura).
    var counter: String?
    /// Frazione nota del passo (viste fatte / totale); nil = dal tempo atteso.
    var fraction: Double?
    /// Secondi attesi (ultima misura, o una stima la prima volta).
    var expected: Double
}

/// v16: lavoro in corso (foto 3D, mondo, cattura, importazione).
struct Job {
    var title: String
    var subtitle: String
    var preview: UIImage?
    var steps: [JobStep]
    var finished: SavedScene?
    var error: String?
    var detail: String = ""

    var isRunning: Bool { finished == nil && error == nil }

    func fraction(now: Date) -> Double {
        let total = steps.reduce(0) { $0 + max($1.expected, 0.1) }
        var done = 0.0
        for step in steps {
            let weight = max(step.expected, 0.1)
            switch step.state {
            case .done: done += weight
            case .running:
                if let f = step.fraction {
                    done += weight * min(max(f, 0), 1)
                } else if let start = step.started {
                    done += weight * min(now.timeIntervalSince(start) / weight, 0.95)
                }
            case .pending: break
            }
        }
        return finished != nil ? 1 : min(done / max(total, 0.1), 0.99)
    }

    func remaining(now: Date) -> Double {
        var left = 0.0
        for step in steps {
            switch step.state {
            case .done: break
            case .pending: left += step.expected
            case .running:
                if let f = step.fraction {
                    left += step.expected * (1 - min(max(f, 0), 1))
                } else if let start = step.started {
                    left += max(step.expected - now.timeIntervalSince(start), 0)
                } else {
                    left += step.expected
                }
            }
        }
        return left
    }
}

@MainActor
final class AppModel: ObservableObject {
    @Published var status: String = ""
    @Published var isWorking = false
    @Published var lastError: String?
    @Published var scenes: [SavedScene] = SceneStore.list()
    @Published var activeScene: LoadedScene?
    /// v16: lavoro mostrato a schermo intero.
    @Published var job: Job?
    /// "Crea mondo": avanzamento, lavoro in sospeso, modalità notte.
    @Published var worldProgress: WorldBuilder.Progress?
    @Published var worldPending: WorldBuilder.State? = WorldBuilder.pending()
    /// v17: "Genera mondo" in sospeso (panorama o profondità).
    @Published var genPending: WorldGenerator.State? = WorldGenerator.pending()
    @Published var nightMode = false {
        didSet { applyNightMode() }
    }
    let worldControl = WorldControl()
    private var savedBrightness: CGFloat?
    private var cancelRequested = false

    let device: MTLDevice? = MTLCreateSystemDefaultDevice()
    private var sharp: SharpModel?
    private var sharpCompute: ComputeChoice?
    private var depthModel: DepthModel?
    private var lama: LaMaInpainter?

    private var defaults: UserDefaults { .standard }

    // MARK: - Passi del lavoro

    private func begin(_ title: String, subtitle: String, preview: UIImage?, steps: [(String, String, Double)]) {
        cancelRequested = false
        worldControl.cancel = false
        lastError = nil
        job = Job(title: title, subtitle: subtitle, preview: preview,
                  steps: steps.map { JobStep(id: $0.0, name: $0.1, expected: expected($0.0, default: $0.2)) })
        isWorking = true
        UIApplication.shared.isIdleTimerDisabled = true
    }

    private func expected(_ id: String, default value: Double) -> Double {
        let last = defaults.double(forKey: "job.\(id)")
        return last > 0 ? last : value
    }

    /// Chiude il passo in corso (salvando la durata) e avvia `id`.
    private func step(_ id: String) {
        guard var job else { return }
        let now = Date()
        for k in job.steps.indices where job.steps[k].state == .running {
            job.steps[k].state = .done
            job.steps[k].counter = nil
            if let start = job.steps[k].started {
                let seconds = now.timeIntervalSince(start)
                job.steps[k].seconds = seconds
                if job.steps[k].fraction == nil { defaults.set(seconds, forKey: "job.\(job.steps[k].id)") }
            }
        }
        if let k = job.steps.firstIndex(where: { $0.id == id }) {
            job.steps[k].state = .running
            job.steps[k].started = now
        }
        self.job = job
    }

    private func updateStep(_ id: String, counter: String?, fraction: Double?, expected: Double? = nil) {
        guard var job, let k = job.steps.firstIndex(where: { $0.id == id }) else { return }
        job.steps[k].counter = counter
        job.steps[k].fraction = fraction
        if let expected { job.steps[k].expected = expected }
        self.job = job
    }

    private func finishJob(_ scene: SavedScene?, detail: String) {
        step("")
        if var current = job {
            for k in current.steps.indices where current.steps[k].state != .done { current.steps[k].state = .done }
            job = current
        }
        job?.finished = scene
        job?.detail = detail
        status = detail
        endWork()
    }

    private func failJob(_ error: Error) {
        let text = error.localizedDescription
        job?.error = text
        lastError = text
        endWork()
    }

    private func endWork() {
        isWorking = false
        nightMode = false
        worldProgress = nil
        UIApplication.shared.isIdleTimerDisabled = false
        scenes = SceneStore.list()
        worldPending = WorldBuilder.pending()
        genPending = WorldGenerator.pending()
    }

    /// Annulla: la foto 3D viene scartata; "Crea mondo" salva il mondo parziale.
    func cancelJob() {
        cancelRequested = true
        worldControl.cancel = true
        if job?.isRunning == false { job = nil }
    }

    func closeJob() {
        guard job?.isRunning != true else { return }
        job = nil
    }

    private struct Cancelled: LocalizedError {
        var errorDescription: String? { "Annullato." }
    }

    // MARK: - Impostazioni salvate (chiavi della v15)

    private var fillSettings: FillModels.Settings {
        var fill = FillModels.Settings()
        let variant = MoebiusVariant(rawValue: defaults.string(forKey: "moebiusVariant") ?? "") ?? .ftPlaces2
        let method = FillMethod(rawValue: defaults.string(forKey: "fillMethod") ?? "") ?? .auto
        fill.variant = variant
        fill.method = method.resolved(variant: variant)
        let crops = defaults.integer(forKey: "moebiusCrops")
        fill.moebiusCrops = crops > 0 ? crops : 4
        fill.depthMode = FillDepthMode(rawValue: defaults.string(forKey: "fillDepthMode") ?? "") ?? .estimated
        return fill
    }

    private var maxTravel: Double {
        let v = defaults.double(forKey: "maxTravel")
        return v > 0 ? v : 0.5
    }

    private var highlightFill: Bool { defaults.bool(forKey: "highlightFill") }

    private var worldStep: Double {
        let v = defaults.double(forKey: "worldStep")
        return v > 0 ? v : 0.75
    }

    private var keepFraction: Double {
        let v = defaults.double(forKey: "keepFraction")
        return v > 0 ? v : 0.5
    }

    private var useSharp: Bool { defaults.string(forKey: "method") == ReconMethod.sharp.rawValue }

    private static func dateName(_ prefix: String) -> String {
        let formatter = DateFormatter()
        formatter.dateStyle = .short
        formatter.timeStyle = .short
        return "\(prefix) \(formatter.string(from: Date()))"
    }

    // MARK: - Stime

    /// Secondi attesi per una foto 3D (somma dei passi dell'ultima volta; 45 s la prima volta).
    func photoEstimate() -> Double {
        expected("load", default: 1) + expected("model", default: 3) + expected("depth", default: 2)
            + expected("layers", default: 25) + expected("splats", default: 10) + expected("save", default: 2)
    }

    /// Stima del tempo (secondi) per `views` viste, dall'ultima misura (15 s/vista la prima volta).
    static func worldEstimate(views: Int) -> Double {
        let perView = UserDefaults.standard.double(forKey: "world.secondsPerView")
        return Double(views) * (perView > 0 ? perView : 15)
    }

    // MARK: - Foto 3D e Mondo dalla foto

    /// Foto -> profondità -> splat (strato vicino, strati nascosti, strato lontano) -> salvataggio.
    /// Con `makeWorld` prosegue subito con "Crea mondo" nello stesso avanzamento.
    func createFromPhoto(_ photo: SpatialPhoto, ambient: Ambient, makeWorld: Bool,
                         generate: WorldGenerator.Roam? = nil) async {
        guard let device, !isWorking else { return }
        let preview = UIImage(cgImage: photo.image)
        let name = Self.dateName("Foto 3D")
        var steps: [(String, String, Double)] = [("load", "Preparo la foto", 1), ("model", "Carico il modello di profondità", 3),
                                                 ("depth", "Calcolo la profondità", 2),
                                                 ("layers", "Ricostruisco dietro gli oggetti", 25),
                                                 ("splats", "Creo gli splat e lo sfondo lontano", 10),
                                                 ("save", "Salvo la foto 3D", 2)]
        if let generate {
            steps += Self.generateSteps(generate)
        } else if makeWorld {
            steps += [("plan", "Preparo la zona percorribile", 2), ("views", "Riempio le viste del mondo", 450.0),
                      ("worldSave", "Salvo il mondo", 5)]
        }
        begin(generate != nil ? "Genero il mondo" : makeWorld ? "Creo il mondo" : "Creo la foto 3D",
              subtitle: "\(name) · \(ambient.label)", preview: preview, steps: steps)

        if useSharp && !makeWorld && generate == nil {
            await sharpPhoto(photo, name: name, device: device)
            return
        }
        do {
            step("load")
            step("model")
            if depthModel == nil {
                depthModel = try await Task.detached(priority: .userInitiated) { try DepthModel.load() }.value
            }
            guard let model = depthModel else { throw DepthModel.DepthError.missing }
            step("depth")
            let depth = try await Task.detached(priority: .userInitiated) { try model.predict(photo.image) }.value
            if cancelRequested { throw Cancelled() }

            // Ambiente: scelto o "Auto" (cielo e distanze).
            var scene = ambient.scene ?? .indoor
            var ambientText = ambient.label
            if ambient == .auto {
                let auto = DepthSplats.autoScene(depth)
                scene = auto.scene
                ambientText = "Auto: \(scene.label)"
            }
            job?.subtitle = "\(name) · \(ambientText)"

            // LaMa e Moebius sono facoltativi; i modelli passano a FillModels (che libera Depth Anything
            // e LaMa prima di Moebius) e tornano qui alla fine, se ancora caricati.
            let fill = FillModels(settings: fillSettings, depth: depthModel, lama: lama)
            depthModel = nil
            lama = nil
            step("layers")
            let start = Date()
            let settings = DepthSplats.Settings(scene: scene, worldScale: ViewerSettings().worldScale,
                                                maxTravel: Float(maxTravel), highlightFill: highlightFill)
            // v17: Genera mondo senza focale EXIF: 65° di campo orizzontale.
            var focalPixels = photo.focalLengthPixels
            if generate != nil && !(focalPixels > 0) {
                focalPixels = Double(photo.image.width) / 2 / tan(65.0 * .pi / 360)
            }
            let (output, stereo) = try await Task.detached(priority: .userInitiated) { [weak self] in
                let stereo = photo.isSpatial ? StereoDepth.fit(photo: photo, disparity: depth) : nil
                let output = try DepthSplats.makeSplatBuffer(image: photo.image,
                                                             focalLengthPixels: focalPixels,
                                                             depth: depth, settings: settings, metric: stereo,
                                                             fill: fill, device: device) { phase in
                    if phase == .splats { Task { @MainActor in self?.step("splats") } }
                }
                return (output, stereo)
            }.value
            depthModel = fill.depth
            lama = fill.lama
            if cancelRequested { throw Cancelled() }
            let seconds = Date().timeIntervalSince(start)

            step("save")
            let basis = output.basis
            let meta = SavedScene(id: UUID(), name: name, date: Date(), splatCount: output.buffer.count + (output.far?.count ?? 0),
                                  isSpatial: photo.isSpatial, baselineMeters: photo.baselineMeters,
                                  fogColor: [basis.fogColor.x, basis.fogColor.y, basis.fogColor.z],
                                  fogDistance: nil, isWorld: false, hasBasis: true, sceneKind: scene.rawValue,
                                  farCount: output.far?.count ?? 0, generatedCount: 0,
                                  source: SavedScene.Kind.photo.rawValue)
            try SceneStore.save(known: output.buffer, far: output.far, meta: meta)
            try? SceneStore.saveBasis(basis, for: meta.id)
            SceneStore.saveThumbnail(photo.image, for: meta.id)
            let detail = photoSummary(output: output, fill: fill, stereo: stereo != nil, photo: photo,
                                      scene: scene, ambientText: ambientText, seconds: seconds)
            if let generate {
                status = detail
                scenes = SceneStore.list()
                try await generateStage(from: meta, roam: generate, seed: UInt64.random(in: 1...UInt64(UInt32.max)))
            } else if makeWorld {
                status = detail
                scenes = SceneStore.list()
                try await worldStage(from: meta)
            } else {
                finishJob(meta, detail: detail)
            }
        } catch is Cancelled {
            job = nil
            endWork()
        } catch {
            failJob(error)
        }
    }

    private func photoSummary(output: DepthSplats.Output, fill: FillModels, stereo: Bool, photo: SpatialPhoto,
                              scene: DepthSplats.Scene, ambientText: String, seconds: Double) -> String {
        let basis = output.basis
        let depthSource: String
        if stereo {
            depthSource = "metri dalla coppia stereo"
        } else if photo.isSpatial {
            depthSource = "stereo non affidabile, ambiente \(ambientText)"
        } else {
            depthSource = "ambiente \(ambientText)"
        }
        let t = output.timings
        let floorText = basis.floor.map { String(format: "pavimento trovato (camera a %.2f m)", $0.d) }
            ?? "pavimento non trovato"
        var text = String(format: "Griglia %ld×%ld, scartati sui salti %ld (%.1f%%), %@, dischi stesi sul pavimento %ld, sul piano tangente %ld. ",
                          basis.width, basis.height, output.skinCount,
                          100 * Double(output.skinCount) / Double(max(1, basis.width * basis.height)),
                          floorText, output.floorCount, output.tangentCount)
        if output.farPixels > 0 {
            text += String(format: "Strato lontano: %ld pixel (cielo %ld) + %ld celle oltre i bordi. ",
                           output.farPixels, output.skyPixels, output.extensionCells)
        }
        text += String(format: "Fatto in %.1f s: %ld splat (%@). %@ Strati: %ld, nascosti: %ld splat (%@%@). Fasi: bordi %.1f s, profondità liscia %.1f s, splat %.1f s.",
                       seconds, output.buffer.count + (output.far?.count ?? 0), depthSource, Self.fillSummary(fill, output: output),
                       output.layerSplats.count, output.background,
                       output.layerSplats.map(String.init).joined(separator: " + "),
                       output.hiddenStep > 1 ? ", passo 2×2" : "", t.rings, t.depth, t.splats)
        return text
    }

    /// SHARP (solo ricerca): foto -> SHARP -> splat -> salvataggio. Niente "Crea mondo".
    private func sharpPhoto(_ photo: SpatialPhoto, name: String, device: MTLDevice) async {
        let raw = defaults.string(forKey: "compute") ?? ""
        let compute = ComputeChoice(rawValue: raw) ?? .cpuOnly
        do {
            step("model")
            if sharp == nil || sharpCompute != compute {
                sharp = nil
                sharpCompute = nil
                let url = try await SharpModel.compiledModelURL()
                sharp = try await SharpModel.load(from: url, compute: compute)
                sharpCompute = compute
            }
            guard let model = sharp else { throw SharpError.modelMissing }
            step("layers")
            let start = Date()
            let settings = GaussianConversion.Settings(keepFraction: Float(keepFraction),
                                                       worldScale: ViewerSettings().worldScale)
            let buffer = try await Task.detached(priority: .userInitiated) {
                let output = try model.predict(image: photo.image, focalLengthPixels: photo.focalLengthPixels)
                return try GaussianConversion.makeSplatBuffer(from: output, imageWidth: photo.image.width,
                                                              imageHeight: photo.image.height,
                                                              focalLengthPixels: photo.focalLengthPixels,
                                                              settings: settings, device: device)
            }.value
            if cancelRequested { throw Cancelled() }
            step("save")
            let fog = Self.fogColor(of: buffer)
            let meta = SavedScene(id: UUID(), name: name, date: Date(), splatCount: buffer.count,
                                  isSpatial: photo.isSpatial, baselineMeters: photo.baselineMeters,
                                  fogColor: [fog.x, fog.y, fog.z], source: SavedScene.Kind.photo.rawValue)
            try SceneStore.save(buffer, meta: meta)
            SceneStore.saveThumbnail(photo.image, for: meta.id)
            finishJob(meta, detail: String(format: "SHARP (%@) in %.0f s: %ld splat.", compute.label,
                                           Date().timeIntervalSince(start), buffer.count))
        } catch is Cancelled {
            job = nil
            endWork()
        } catch {
            failJob(error)
        }
    }

    // MARK: - Crea mondo

    /// Zona e viste per la foto scelta (per mostrare la stima del tempo prima di iniziare).
    func planWorld(_ scene: SavedScene) -> WorldBuilder.State? {
        do {
            return try WorldBuilder.prepare(source: scene, settings: worldSettings())
        } catch {
            lastError = error.localizedDescription
            return nil
        }
    }

    private func worldSettings() -> WorldBuilder.Settings {
        var settings = WorldBuilder.Settings()
        settings.viewStep = Float(worldStep)
        settings.highlight = highlightFill
        settings.variant = (MoebiusVariant(rawValue: defaults.string(forKey: "moebiusVariant") ?? "") ?? .ftPlaces2).rawValue
        settings.worldScale = ViewerSettings().worldScale
        return settings
    }

    /// "Crea mondo da questa": avanzamento a schermo intero.
    func createWorld(from scene: SavedScene) async {
        guard !isWorking else { return }
        let kind = DepthSplats.Scene(rawValue: scene.sceneKind ?? "") ?? .mixed
        begin("Creo il mondo", subtitle: "\(scene.name) · \(kind.label)",
              preview: SceneStore.thumbnail(scene.id),
              steps: [("plan", "Preparo la zona percorribile", 2), ("views", "Riempio le viste del mondo", 450.0),
                      ("worldSave", "Salvo il mondo", 5)])
        do {
            try await worldStage(from: scene)
        } catch {
            failJob(error)
        }
    }

    /// Riprende il mondo in sospeso.
    func resumeWorld() async {
        guard !isWorking, let pending = worldPending else { return }
        begin("Creo il mondo", subtitle: "\(pending.sourceName) · vista \(pending.next + 1) di \(pending.views.count)",
              preview: SceneStore.thumbnail(pending.sourceID),
              steps: [("views", "Riempio le viste del mondo", Self.worldEstimate(views: pending.views.count - pending.next)),
                      ("worldSave", "Salvo il mondo", 5)])
        do {
            try await runWorld(pending, isNew: false)
        } catch {
            failJob(error)
        }
    }

    private func worldStage(from scene: SavedScene) async throws {
        step("plan")
        let settings = worldSettings()
        let state = try await Task.detached(priority: .userInitiated) {
            try WorldBuilder.prepare(source: scene, settings: settings)
        }.value
        if cancelRequested { throw Cancelled() }
        try await runWorld(state, isNew: true)
    }

    /// Lavora con l'app aperta e lo schermo acceso; se l'app va in background si mette in pausa
    /// (`worldControl.pause`) e al ritorno riprende da dove era.
    private func runWorld(_ state: WorldBuilder.State, isNew: Bool, stepID: String = "views", prefix: String = "") async throws {
        // Memoria: niente modelli della foto mentre lavorano Moebius e Depth Anything.
        depthModel = nil
        lama = nil
        sharp = nil
        if isNew { WorldBuilder.start(state) }
        worldPending = state
        let total = state.views.count
        step(stepID)
        updateStep(stepID, counter: "\(min(state.next + 1, max(total, 1)))/\(total)",
                   fraction: Double(state.next) / Double(max(total, 1)),
                   expected: Self.worldEstimate(views: total))
        let control = worldControl
        let (meta, summary) = try await Task.detached(priority: .userInitiated) { [weak self] in
            let builder = try WorldBuilder(state: state)
            let meta = try builder.run(progress: { progress in
                Task { @MainActor in
                    guard let self else { return }
                    self.worldProgress = progress
                    self.updateStep(stepID, counter: "\(progress.view)/\(progress.total) · \(progress.phase.rawValue)",
                                    fraction: Double(progress.view - 1) / Double(max(progress.total, 1)),
                                    expected: Double(progress.total) * progress.secondsPerView)
                }
            }, pause: { control.pause }, cancel: { control.cancel })
            return (meta, builder.summary(totalSplats: meta.splatCount))
        }.value
        WorldBuilder.discardPending()
        worldPending = nil
        step("worldSave")
        finishJob(meta, detail: prefix + summary)
    }

    // MARK: - Genera mondo (v17)

    /// Fasi: "Panorama k/N", "Profondità k/N", "Splat", "Camminata k/N", "Salvataggio".
    private static func generateSteps(_ roam: WorldGenerator.Roam) -> [(String, String, Double)] {
        let estimate = WorldGenerator.estimate(roam: roam)
        let perCall = estimate.seconds / Double(max(estimate.calls, 1))
        var steps: [(String, String, Double)] = [("panorama", "Panorama", Double(WorldGenerator.tilePlan().count + 2) * perCall),
                                                 ("panodepth", "Profondità", 30), ("gensplats", "Splat", 40)]
        if roam != .look { steps.append(("walk", "Camminata", Double(roam.walkCalls) * perCall)) }
        steps.append(("worldSave", "Salvataggio", 10))
        return steps
    }

    /// Stima per il pulsante: chiamate a Moebius × tempo medio misurato per chiamata (10 s la prima volta).
    func generateEstimate(_ roam: WorldGenerator.Roam) -> (calls: Int, seconds: Double) {
        let e = WorldGenerator.estimate(roam: roam)
        return (e.calls, e.seconds + photoEstimate())
    }

    private var generatorSettings: (variant: String, viewStep: Float) {
        ((MoebiusVariant(rawValue: defaults.string(forKey: "moebiusVariant") ?? "") ?? .ftPlaces2).rawValue, Float(worldStep))
    }

    private func generateStage(from photo: SavedScene, roam: WorldGenerator.Roam, seed: UInt64) async throws {
        let settings = generatorSettings
        let highlight = highlightFill
        let scale = ViewerSettings().worldScale
        let state = try await Task.detached(priority: .userInitiated) {
            try WorldGenerator.prepare(photo: photo, seed: seed, roam: roam, variant: settings.variant,
                                       highlight: highlight, worldScale: scale, viewStep: settings.viewStep)
        }.value
        if cancelRequested { throw Cancelled() }
        WorldGenerator.start(state)
        try await runGenerator(state)
    }

    /// Esegue (o riprende) il generatore, poi la camminata nello stesso avanzamento.
    private func runGenerator(_ state: WorldGenerator.State) async throws {
        depthModel = nil
        lama = nil
        sharp = nil
        genPending = state
        let control = worldControl
        let result = try await Task.detached(priority: .userInitiated) { [weak self] in
            let generator = try WorldGenerator(state: state)
            return try generator.run(progress: { progress in
                let preview = progress.preview.map { UIImage(cgImage: $0) }
                Task { @MainActor in
                    guard let self else { return }
                    switch progress.phase {
                    case .panorama:
                        if self.job?.steps.first(where: { $0.id == "panorama" })?.state != .running { self.step("panorama") }
                        self.updateStep("panorama", counter: "\(progress.index)/\(progress.total)",
                                        fraction: Double(progress.index - 1) / Double(max(progress.total, 1)))
                        if let preview { self.job?.preview = preview }
                    case .depth:
                        if self.job?.steps.first(where: { $0.id == "panodepth" })?.state != .running { self.step("panodepth") }
                        self.updateStep("panodepth", counter: "\(progress.index)/\(progress.total)",
                                        fraction: Double(progress.index - 1) / Double(max(progress.total, 1)))
                    case .splats:
                        self.step("gensplats")
                    case .save:
                        self.step("worldSave")
                    }
                }
            }, pause: { control.pause }, cancel: { control.cancel })
        }.value
        genPending = nil
        scenes = SceneStore.list()
        if let preview = SceneStore.thumbnail(result.scene.id) { job?.preview = preview }
        if let walk = result.walk, !worldControl.cancel {
            try await runWorld(walk, isNew: true, stepID: "walk", prefix: result.summary + " ")
        } else {
            finishJob(result.scene, detail: result.summary)
        }
    }

    /// "Rigenera (altra variante)": stesso punto di partenza (foto 3D), seme diverso.
    func regenerate(_ scene: SavedScene) async {
        guard !isWorking, let photoID = scene.photoID,
              let photo = SceneStore.list().first(where: { $0.id == photoID }) else {
            lastError = "Serve la foto 3D di partenza (eliminata?)."
            return
        }
        let roam = WorldGenerator.Roam(rawValue: scene.roam ?? "") ?? .steps
        let kind = DepthSplats.Scene(rawValue: photo.sceneKind ?? "") ?? .indoor
        begin("Genero il mondo", subtitle: "\(photo.name) · \(kind.label) · altra variante",
              preview: SceneStore.thumbnail(photo.id), steps: Self.generateSteps(roam))
        do {
            var seed = UInt64.random(in: 1...UInt64(UInt32.max))
            if seed == scene.seed { seed &+= 1 }
            try await generateStage(from: photo, roam: roam, seed: seed)
        } catch is Cancelled {
            job = nil
            endWork()
        } catch {
            failJob(error)
        }
    }

    /// Riprende "Genera mondo" in sospeso.
    func resumeGenerated() async {
        guard !isWorking, let pending = genPending else { return }
        begin("Genero il mondo", subtitle: "\(pending.photoName) · ripresa", preview: SceneStore.thumbnail(pending.photoID),
              steps: Self.generateSteps(pending.roamValue))
        do {
            try await runGenerator(pending)
        } catch {
            failJob(error)
        }
    }

    func discardGenerated() {
        WorldGenerator.discardPending()
        genPending = nil
    }

    func discardWorld() {
        WorldBuilder.discardPending()
        worldPending = nil
    }

    /// Modalità notte: schermo al minimo (nero con l'avanzamento), per lasciarlo in carica.
    private func applyNightMode() {
        if nightMode {
            if savedBrightness == nil { savedBrightness = UIScreen.main.brightness }
            UIScreen.main.brightness = 0.02
        } else if let saved = savedBrightness {
            UIScreen.main.brightness = saved
            savedBrightness = nil
        }
    }

    /// "Riempimento: Moebius K ritagli (+ LaMa J), passi N, Y s; profondità: stimata/liscia" + dettagli.
    private static func fillSummary(_ fill: FillModels, output: DepthSplats.Output) -> String {
        let t = output.timings
        var text: String
        if output.layerSplats.isEmpty {
            text = "Riempimento: niente da riempire."
        } else if !output.inpainted && fill.moebiusUsed + fill.lamaUsed == 0 {
            text = "Riempimento: nessun modello, colore allungato."
        } else if fill.moebiusUsed > 0 {
            text = String(format: "Riempimento: Moebius %ld ritagli (+ LaMa %ld), passi %ld, %.1f s",
                          fill.moebiusUsed, fill.lamaUsed, fill.settings.steps, t.lama)
            let each = fill.moebiusCropSeconds.map { String(format: "%.1f", $0) }.joined(separator: " / ")
            text += String(format: " (Moebius %@ s a ritaglio, caricamento %.1f s, memoria di picco %ld MB)",
                           each, fill.moebiusLoadSeconds, fill.peakMB)
        } else {
            text = String(format: "Riempimento: LaMa %ld ritagli, %.1f s", fill.lamaUsed, t.lama)
        }
        if !output.layerSplats.isEmpty {
            if fill.settings.depthMode == .estimated {
                text += String(format: "; profondità: stimata in %ld zone su %ld (le altre lisce), %.1f s",
                               fill.estimatedZones, fill.totalZones, t.estimate)
            } else {
                text += "; profondità: liscia"
            }
            text += "."
        }
        if !fill.notes.isEmpty {
            text += " Note: " + Array(Set(fill.notes)).sorted().joined(separator: "; ") + "."
        }
        return text
    }

    // MARK: - Cattura e importazione

    /// Scatti della cattura ambiente -> profondità (Depth Anything + LiDAR) -> una sola scena.
    func processCapture(_ frames: [CapturedFrame]) async {
        guard let device, !isWorking else { return }
        let detail = defaults.integer(forKey: "captureDetail")
        let maxSplats = detail > 0 ? detail : 4_000_000
        let name = Self.dateName("Ambiente")
        let total = frames.count
        begin("Unisco gli scatti", subtitle: "\(name) · \(total) scatti", preview: nil,
              steps: [("model", "Carico il modello di profondità", 3), ("fuse", "Unisco gli scatti", Double(total) * 2),
                      ("save", "Salvo la scena", 2)])
        do {
            step("model")
            if depthModel == nil {
                depthModel = try? await Task.detached(priority: .userInitiated) { try DepthModel.load() }.value
            }
            let model = depthModel
            step("fuse")
            updateStep("fuse", counter: "0 di \(total)", fraction: 0)
            let start = Date()
            let settings = SceneFusion.Settings(maxSplats: maxSplats, worldScale: ViewerSettings().worldScale)
            let result = try await Task.detached(priority: .userInitiated) {
                try SceneFusion.fuse(frames: frames, depthModel: model, settings: settings, device: device) { done in
                    Task { @MainActor [weak self] in
                        self?.updateStep("fuse", counter: "\(done) di \(total)", fraction: Double(done) / Double(max(total, 1)))
                    }
                }
            }.value
            if cancelRequested { throw Cancelled() }
            step("save")
            let fog = Self.fogColor(of: result.buffer)
            let meta = SavedScene(id: UUID(), name: name, date: Date(), splatCount: result.buffer.count,
                                  isSpatial: false, baselineMeters: nil, fogColor: [fog.x, fog.y, fog.z],
                                  source: SavedScene.Kind.capture.rawValue)
            try SceneStore.save(result.buffer, meta: meta)
            finishJob(meta, detail: String(format: "Ambiente pronto in %.0f s: %ld splat da %ld scatti su %ld%@.",
                                           Date().timeIntervalSince(start), result.buffer.count, result.usedFrames,
                                           total, model == nil ? " (solo LiDAR)" : ""))
        } catch is Cancelled {
            job = nil
            endWork()
        } catch {
            failJob(error)
        }
    }

    /// Importa una scena già pronta (PLY/SPZ/.splat) creata da un'altra app.
    func importFile(_ url: URL) async {
        guard let device, !isWorking else { return }
        let flip = defaults.object(forKey: "importFlip") as? Bool ?? true
        begin("Importo la scena", subtitle: url.lastPathComponent, preview: nil,
              steps: [("import", "Leggo il file", 5), ("save", "Salvo la scena", 2)])
        let access = url.startAccessingSecurityScopedResource()
        defer { if access { url.stopAccessingSecurityScopedResource() } }
        do {
            step("import")
            // Copia locale: i file di iCloud o di altre app possono non restare leggibili durante il caricamento.
            let local = FileManager.default.temporaryDirectory
                .appendingPathComponent(UUID().uuidString)
                .appendingPathExtension(url.pathExtension)
            try FileManager.default.copyItem(at: url, to: local)
            defer { try? FileManager.default.removeItem(at: local) }
            let settings = SplatImporter.Settings(keepFraction: Float(keepFraction),
                                                  worldScale: ViewerSettings().worldScale,
                                                  flipFromOpenCV: flip)
            let start = Date()
            let result = try await Task.detached(priority: .userInitiated) {
                try await SplatImporter.load(url: local, settings: settings, device: device)
            }.value
            step("save")
            let fog = Self.fogColor(of: result.buffer)
            let meta = SavedScene(id: UUID(), name: url.deletingPathExtension().lastPathComponent, date: Date(),
                                  splatCount: result.buffer.count, isSpatial: false, baselineMeters: nil,
                                  fogColor: [fog.x, fog.y, fog.z], source: SavedScene.Kind.imported.rawValue)
            try SceneStore.save(result.buffer, meta: meta)
            finishJob(meta, detail: String(format: "Importata in %.0f s: %ld splat%@.", Date().timeIntervalSince(start),
                                           result.buffer.count, result.isSharp ? " (file SHARP)" : ""))
        } catch {
            failJob(error)
        }
    }

    /// Colore di nebbia dagli splat (scene senza foto): media dei colori schiarita a metà verso il bianco.
    static func fogColor(of buffer: MetalBuffer<EncodedSplatPoint>) -> SIMD3<Float> {
        let count = buffer.count
        guard count > 0 else { return SIMD3(repeating: 0.8) }
        let step = max(1, count / 100_000)
        var sum = SIMD3<Double>.zero
        var n = 0.0
        var i = 0
        let c0 = SplatPoint.Color.SH_C0
        while i < count {
            let c = simd_clamp(buffer.values[i].sh0 * c0 + 0.5, SIMD3(repeating: 0), SIMD3(repeating: 1))
            sum += SIMD3<Double>(Double(c.x), Double(c.y), Double(c.z))
            n += 1
            i += step
        }
        let mean = SIMD3<Float>(Float(sum.x / n), Float(sum.y / n), Float(sum.z / n))
        return 0.5 * mean + 0.5
    }

    // MARK: - Scene

    func open(_ scene: SavedScene) {
        guard let device else { return }
        do {
            let layers = try SceneStore.loadLayers(scene, device: device)
            var meta = scene
            // v16: mai nero: anche le scene senza colore di nebbia (catture, importazioni, v14) ne hanno uno.
            if meta.fogColor?.count != 3 {
                let fog = Self.fogColor(of: layers.known)
                meta.fogColor = [fog.x, fog.y, fog.z]
                SceneStore.update(meta)
            }
            let c = meta.fogColor ?? [0.8, 0.8, 0.8]
            let fog = StereoRenderer.Fog(color: SIMD3(c[0], c[1], c[2]), distance: meta.fogDistance)
            var snapshot: ((CGImage) -> Void)?
            if !SceneStore.hasThumbnail(scene.id) {
                let id = scene.id
                snapshot = { [weak self] image in
                    SceneStore.saveThumbnail(image, for: id)
                    self?.scenes = SceneStore.list()
                }
            }
            activeScene = LoadedScene(name: scene.name, splats: layers.known, fog: fog,
                                      zone: scene.isWorld == true ? SceneStore.loadZone(scene.id) : nil,
                                      generated: layers.generated, far: layers.far, onSnapshot: snapshot)
            scenes = SceneStore.list()
        } catch {
            lastError = error.localizedDescription
        }
    }

    func rename(_ scene: SavedScene, to name: String) {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        var meta = scene
        meta.name = trimmed
        SceneStore.update(meta)
        scenes = SceneStore.list()
    }

    func delete(_ scene: SavedScene) {
        SceneStore.delete(scene)
        scenes = SceneStore.list()
    }
}
