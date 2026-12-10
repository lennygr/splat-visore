import Foundation
import Metal
import MetalSplatter
import PhotosUI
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

@MainActor
final class AppModel: ObservableObject {
    @Published var status: String = "Scegli una foto spaziale (o normale) dalla libreria."
    @Published var isWorking = false
    /// Inizio della fase in corso: la UI mostra i secondi trascorsi.
    @Published var phaseStart: Date?
    @Published var lastError: String?
    @Published var scenes: [SavedScene] = SceneStore.list()
    @Published var activeScene: LoadedScene?
    /// "Crea mondo": avanzamento, lavoro in sospeso, modalità notte.
    @Published var worldProgress: WorldBuilder.Progress?
    @Published var worldPending: WorldBuilder.State? = WorldBuilder.pending()
    @Published var nightMode = false {
        didSet { applyNightMode() }
    }
    let worldControl = WorldControl()
    private var savedBrightness: CGFloat?

    let device: MTLDevice? = MTLCreateSystemDefaultDevice()
    private var sharp: SharpModel?
    private var sharpCompute: ComputeChoice?
    private var depthModel: DepthModel?
    private var lama: LaMaInpainter?

    /// Scatti della cattura ambiente -> profondità (Depth Anything + LiDAR) -> una sola scena -> visore.
    func processCapture(_ frames: [CapturedFrame], maxSplats: Int) async {
        guard let device else { lastError = "Metal non disponibile."; return }
        isWorking = true
        lastError = nil
        UIApplication.shared.isIdleTimerDisabled = true
        defer {
            isWorking = false
            phaseStart = nil
            UIApplication.shared.isIdleTimerDisabled = false
        }

        do {
            if depthModel == nil {
                setPhase("1/2 Carico il modello di profondità…")
                depthModel = try? await Task.detached(priority: .userInitiated) {
                    try DepthModel.load()
                }.value
            }
            let model = depthModel
            let total = frames.count
            setPhase("2/2 Unisco \(total) scatti…")
            let start = Date()
            let settings = SceneFusion.Settings(maxSplats: maxSplats, worldScale: ViewerSettings().worldScale)
            let result = try await Task.detached(priority: .userInitiated) {
                try SceneFusion.fuse(frames: frames, depthModel: model, settings: settings, device: device) { done in
                    Task { @MainActor [weak self] in
                        self?.status = "2/2 Unisco gli scatti: \(done)/\(total)…"
                    }
                }
            }.value
            let seconds = Date().timeIntervalSince(start)

            let formatter = DateFormatter()
            formatter.dateStyle = .short
            formatter.timeStyle = .short
            let meta = SavedScene(id: UUID(),
                                  name: "Ambiente \(formatter.string(from: Date()))",
                                  date: Date(),
                                  splatCount: result.buffer.count,
                                  isSpatial: false,
                                  baselineMeters: nil)
            try SceneStore.save(result.buffer, meta: meta)
            scenes = SceneStore.list()

            status = String(format: "Ambiente pronto in %.0f s: %ld splat da %ld scatti su %ld%@.",
                            seconds, result.buffer.count, result.usedFrames, total,
                            model == nil ? " (solo LiDAR)" : "")
            activeScene = LoadedScene(name: meta.name, splats: result.buffer)
        } catch {
            lastError = error.localizedDescription
            status = "Cattura non elaborata."
        }
    }

    /// Foto -> Depth Anything -> una gaussiana per pixel -> salvataggio -> visore.
    func processDepth(_ item: PhotosPickerItem, scene: DepthSplats.Scene,
                      maxTravel: Double = 0.5, highlightFill: Bool = false,
                      fillSettings: FillModels.Settings = FillModels.Settings()) async {
        guard let device else { lastError = "Metal non disponibile."; return }
        isWorking = true
        lastError = nil
        UIApplication.shared.isIdleTimerDisabled = true
        defer {
            isWorking = false
            phaseStart = nil
            UIApplication.shared.isIdleTimerDisabled = false
        }

        do {
            setPhase("Carico la foto…")
            guard let data = try await item.loadTransferable(type: Data.self) else {
                throw SpatialPhotoError.cannotOpen
            }
            let photo = try await Task.detached(priority: .userInitiated) {
                try SpatialPhotoLoader.load(data: data)
            }.value

            if depthModel == nil {
                setPhase("1/2 Carico il modello di profondità…")
                depthModel = try await Task.detached(priority: .userInitiated) {
                    try DepthModel.load()
                }.value
            }
            guard depthModel != nil else { throw DepthModel.DepthError.missing }
            // LaMa e Moebius sono facoltativi: se mancano o non si caricano, lo sfondo usa il colore
            // allungato. I modelli passano a FillModels (che libera Depth Anything e LaMa prima di
            // Moebius) e tornano qui alla fine, se ancora caricati.
            let fill = FillModels(settings: fillSettings, depth: depthModel, lama: lama)
            self.depthModel = nil
            lama = nil

            setPhase("2/2 Calcolo la profondità, lo sfondo nascosto e la scena…")
            let start = Date()
            let settings = DepthSplats.Settings(scene: scene, worldScale: ViewerSettings().worldScale,
                                                maxTravel: Float(maxTravel), highlightFill: highlightFill)
            let (output, stereo) = try await Task.detached(priority: .userInitiated) {
                // Nessun riferimento a Depth Anything resta qui: FillModels può liberarlo prima di Moebius.
                let depth: DepthMap = try {
                    guard let model = fill.useDepth() else { throw DepthModel.DepthError.missing }
                    return try model.predict(photo.image)
                }()
                let stereo = photo.isSpatial ? StereoDepth.fit(photo: photo, disparity: depth) : nil
                let output = try DepthSplats.makeSplatBuffer(image: photo.image,
                                                             focalLengthPixels: photo.focalLengthPixels,
                                                             depth: depth,
                                                             settings: settings,
                                                             metric: stereo,
                                                             fill: fill,
                                                             device: device)
                return (output, stereo)
            }.value
            self.depthModel = fill.depth
            lama = fill.lama
            let buffer = output.buffer
            let seconds = Date().timeIntervalSince(start)

            let formatter = DateFormatter()
            formatter.dateStyle = .short
            formatter.timeStyle = .short
            let basis = output.basis
            let meta = SavedScene(id: UUID(),
                                  name: "Foto 3D \(formatter.string(from: Date()))",
                                  date: Date(),
                                  splatCount: buffer.count,
                                  isSpatial: photo.isSpatial,
                                  baselineMeters: photo.baselineMeters,
                                  fogColor: [basis.fogColor.x, basis.fogColor.y, basis.fogColor.z],
                                  fogDistance: nil,
                                  isWorld: false,
                                  hasBasis: true,
                                  sceneKind: scene.rawValue)
            try SceneStore.save(buffer, meta: meta)
            try? SceneStore.saveBasis(basis, for: meta.id)
            scenes = SceneStore.list()

            let depthSource: String
            if stereo != nil {
                depthSource = "metri dalla coppia stereo"
            } else if photo.isSpatial {
                depthSource = "stereo non affidabile, ambiente \(scene.label)"
            } else {
                depthSource = "ambiente \(scene.label)"
            }
            // Diagnostica del riempimento dietro gli oggetti (l'utente non può fare debug).
            let t = output.timings
            let floorText = basis.floor.map { String(format: "pavimento trovato (camera a %.2f m)", $0.d) }
                ?? "pavimento non trovato"
            let gridText = String(format: "Griglia %ld×%ld, scartati a pelle %ld (%.1f%%), %@, dischi stesi sul pavimento %ld. ",
                                  basis.width, basis.height, output.skinCount,
                                  100 * Double(output.skinCount) / Double(max(1, basis.width * basis.height)),
                                  floorText, output.floorCount)
            status = gridText + String(format: "Fatto in %.1f s: %ld splat (%@). %@ Strati: %ld, nascosti: %ld splat (%@%@). Fasi: bordi %.1f s, profondità liscia %.1f s, splat %.1f s.",
                            seconds, buffer.count, depthSource, Self.fillSummary(fill, output: output),
                            output.layerSplats.count, output.background,
                            output.layerSplats.map(String.init).joined(separator: " + "),
                            output.hiddenStep > 1 ? ", passo 2×2" : "",
                            t.rings, t.depth, t.splats)
            activeScene = LoadedScene(name: meta.name, splats: buffer,
                                      fog: StereoRenderer.Fog(color: basis.fogColor, distance: nil))
        } catch {
            lastError = error.localizedDescription
            status = "Errore durante: \(status)"
        }
    }

    // MARK: - Crea mondo

    /// Zona e viste per la foto scelta (per mostrare la stima del tempo prima di iniziare).
    func planWorld(_ scene: SavedScene, viewStep: Double, highlight: Bool,
                   variant: MoebiusVariant) -> WorldBuilder.State? {
        var settings = WorldBuilder.Settings()
        settings.viewStep = Float(viewStep)
        settings.highlight = highlight
        settings.variant = variant.rawValue
        settings.worldScale = ViewerSettings().worldScale
        do {
            return try WorldBuilder.prepare(source: scene, settings: settings)
        } catch {
            lastError = error.localizedDescription
            return nil
        }
    }

    /// Stima del tempo (secondi) per `views` viste, dall'ultima misura (15 s/vista la prima volta).
    static func worldEstimate(views: Int) -> Double {
        let perView = UserDefaults.standard.double(forKey: "world.secondsPerView")
        return Double(views) * (perView > 0 ? perView : 15)
    }

    /// Avvia (o riprende) "Crea mondo". Lavora con l'app aperta e lo schermo acceso; se l'app va in
    /// background si mette in pausa (`worldControl.pause`) e al ritorno riprende da dove era.
    func runWorld(_ state: WorldBuilder.State, isNew: Bool) async {
        guard !isWorking else { return }
        isWorking = true
        lastError = nil
        UIApplication.shared.isIdleTimerDisabled = true
        // Memoria: niente modelli della foto mentre lavorano Moebius e Depth Anything.
        depthModel = nil
        lama = nil
        sharp = nil
        if isNew { WorldBuilder.start(state) }
        worldPending = state
        worldControl.cancel = false
        setPhase("Crea mondo: carico la scena (\(state.views.count) viste)…")
        let control = worldControl
        defer {
            isWorking = false
            phaseStart = nil
            worldProgress = nil
            nightMode = false
            UIApplication.shared.isIdleTimerDisabled = false
        }
        do {
            let (meta, summary) = try await Task.detached(priority: .userInitiated) { [weak self] in
                let builder = try WorldBuilder(state: state)
                let meta = try builder.run(progress: { progress in
                    Task { @MainActor in
                        self?.worldProgress = progress
                        self?.status = "Vista \(progress.view)/\(progress.total) — \(progress.phase.rawValue)…"
                    }
                }, pause: { control.pause }, cancel: { control.cancel })
                return (meta, builder.summary(totalSplats: meta.splatCount))
            }.value
            WorldBuilder.discardPending()
            worldPending = nil
            scenes = SceneStore.list()
            status = summary
            open(meta)
        } catch {
            lastError = error.localizedDescription
            status = "Crea mondo interrotto: puoi riprenderlo o scartarlo."
            worldPending = WorldBuilder.pending()
        }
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

    /// Fase 1: foto -> SHARP -> splat -> salvataggio -> visore.
    /// - Parameter keepFraction: frazione di splat da tenere (meno splat = più fluido).
    func process(_ item: PhotosPickerItem, keepFraction: Double, compute: ComputeChoice) async {
        guard let device else { lastError = "Metal non disponibile."; return }
        isWorking = true
        lastError = nil
        // Schermo sempre acceso durante il lavoro: se si blocca, iOS sospende l'app e il calcolo.
        UIApplication.shared.isIdleTimerDisabled = true
        defer {
            isWorking = false
            phaseStart = nil
            UIApplication.shared.isIdleTimerDisabled = false
        }

        do {
            setPhase("Carico la foto…")
            guard let data = try await item.loadTransferable(type: Data.self) else {
                throw SpatialPhotoError.cannotOpen
            }
            let photo = try await Task.detached(priority: .userInitiated) {
                try SpatialPhotoLoader.load(data: data)
            }.value

            let kind: String
            if photo.isSpatial {
                let baseline = photo.baselineMeters.map { String(format: "%.1f mm", $0 * 1000) } ?? "n/d"
                kind = "Foto spaziale (baseline \(baseline))."
            } else {
                kind = "Foto normale."
            }

            var loadSeconds: Double?
            if sharp == nil || sharpCompute != compute {
                sharp = nil  // libera la memoria del modello caricato con l'altra scelta
                sharpCompute = nil
                setPhase("\(kind) 1/3 Preparo il modello (solo la prima volta)…")
                let url = try await SharpModel.compiledModelURL()
                setPhase("\(kind) 2/3 Carico il modello (\(compute.label))…" + lastTimeHint("load", compute))
                let loadStart = Date()
                sharp = try await SharpModel.load(from: url, compute: compute)
                sharpCompute = compute
                loadSeconds = Date().timeIntervalSince(loadStart)
                saveTime(loadSeconds!, "load", compute)
            }
            guard let model = sharp else { throw SharpError.modelMissing }

            setPhase("3/3 Ricostruisco la scena in 3D (\(compute.label))…" + lastTimeHint("run", compute))
            let start = Date()
            let settings = GaussianConversion.Settings(keepFraction: Float(keepFraction),
                                                       worldScale: ViewerSettings().worldScale)
            let buffer = try await Task.detached(priority: .userInitiated) {
                let output = try model.predict(image: photo.image, focalLengthPixels: photo.focalLengthPixels)
                return try GaussianConversion.makeSplatBuffer(from: output,
                                                              imageWidth: photo.image.width,
                                                              imageHeight: photo.image.height,
                                                              focalLengthPixels: photo.focalLengthPixels,
                                                              settings: settings,
                                                              device: device)
            }.value
            let seconds = Date().timeIntervalSince(start)
            saveTime(seconds, "run", compute)

            let formatter = DateFormatter()
            formatter.dateStyle = .short
            formatter.timeStyle = .short
            let meta = SavedScene(id: UUID(),
                                  name: "Scena \(formatter.string(from: Date()))",
                                  date: Date(),
                                  splatCount: buffer.count,
                                  isSpatial: photo.isSpatial,
                                  baselineMeters: photo.baselineMeters)
            try SceneStore.save(buffer, meta: meta)
            scenes = SceneStore.list()

            status = String(format: "Fatto (%@) in %.0f s: %ld splat.", compute.label, seconds, buffer.count)
            if let loadSeconds {
                status += String(format: " Modello caricato in %.0f s.", loadSeconds)
            }
            activeScene = LoadedScene(name: meta.name, splats: buffer)
        } catch {
            lastError = error.localizedDescription
            status = "Errore durante: \(status)"
        }
    }

    /// Importa una scena già pronta (PLY/SPZ/.splat) creata da un'altra app e la apre nel visore.
    func importFile(_ url: URL, keepFraction: Double, flipFromOpenCV: Bool) async {
        guard let device else { lastError = "Metal non disponibile."; return }
        isWorking = true
        lastError = nil
        defer {
            isWorking = false
            phaseStart = nil
        }
        let access = url.startAccessingSecurityScopedResource()
        defer { if access { url.stopAccessingSecurityScopedResource() } }

        do {
            setPhase("Importo \(url.lastPathComponent)…")
            // Copia locale: i file di iCloud o di altre app possono non restare leggibili durante il caricamento.
            let local = FileManager.default.temporaryDirectory
                .appendingPathComponent(UUID().uuidString)
                .appendingPathExtension(url.pathExtension)
            try FileManager.default.copyItem(at: url, to: local)
            defer { try? FileManager.default.removeItem(at: local) }

            let settings = SplatImporter.Settings(keepFraction: Float(keepFraction),
                                                  worldScale: ViewerSettings().worldScale,
                                                  flipFromOpenCV: flipFromOpenCV)
            let start = Date()
            let result = try await Task.detached(priority: .userInitiated) {
                try await SplatImporter.load(url: local, settings: settings, device: device)
            }.value
            let seconds = Date().timeIntervalSince(start)

            let meta = SavedScene(id: UUID(),
                                  name: url.deletingPathExtension().lastPathComponent,
                                  date: Date(),
                                  splatCount: result.buffer.count,
                                  isSpatial: false,
                                  baselineMeters: nil)
            try SceneStore.save(result.buffer, meta: meta)
            scenes = SceneStore.list()

            status = String(format: "Importata in %.0f s: %ld splat%@.", seconds, result.buffer.count,
                            result.isSharp ? " (file SHARP)" : "")
            activeScene = LoadedScene(name: meta.name, splats: result.buffer)
        } catch {
            lastError = error.localizedDescription
            status = "Importazione non riuscita."
        }
    }

    private func setPhase(_ text: String) {
        status = text
        phaseStart = Date()
    }

    // Tempi misurati l'ultima volta, per fase e processore: Core ML non dà una percentuale vera.
    private func saveTime(_ seconds: Double, _ phase: String, _ compute: ComputeChoice) {
        UserDefaults.standard.set(seconds, forKey: "lastTime.\(phase).\(compute.rawValue)")
    }

    private func lastTimeHint(_ phase: String, _ compute: ComputeChoice) -> String {
        let seconds = UserDefaults.standard.double(forKey: "lastTime.\(phase).\(compute.rawValue)")
        return seconds > 0 ? String(format: " L'ultima volta: %.0f s.", seconds) : ""
    }

    func open(_ scene: SavedScene) {
        guard let device else { return }
        do {
            let buffer = try SceneStore.load(scene, device: device)
            var fog: StereoRenderer.Fog?
            if let c = scene.fogColor, c.count == 3 {
                fog = StereoRenderer.Fog(color: SIMD3(c[0], c[1], c[2]), distance: scene.fogDistance)
            }
            activeScene = LoadedScene(name: scene.name, splats: buffer, fog: fog,
                                      zone: scene.isWorld == true ? SceneStore.loadZone(scene.id) : nil)
        } catch {
            lastError = error.localizedDescription
        }
    }

    func delete(_ scene: SavedScene) {
        SceneStore.delete(scene)
        scenes = SceneStore.list()
    }
}
