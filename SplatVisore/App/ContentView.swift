import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @StateObject private var model = AppModel()
    @StateObject private var downloader = ModelDownloader()
    @StateObject private var moebiusDownloader = MoebiusDownloader()
    @State private var pickerItem: PhotosPickerItem?
    @State private var showImporter = false
    @State private var showCapture = false
    @AppStorage("captureDetail") private var captureDetail: Int = 4_000_000

    @AppStorage("keepFraction") private var keepFraction: Double = 0.5
    @AppStorage("compute") private var compute: ComputeChoice = .cpuOnly
    @AppStorage("neckModel") private var neckModel: Bool = true
    @AppStorage("positionTracking") private var positionTracking: Bool = true
    @AppStorage("pinchGesture") private var pinchGesture: Bool = true
    @AppStorage("renderScale") private var renderScale: Double = 1.0
    @AppStorage("importFlip") private var importFlip: Bool = true
    @AppStorage("method") private var method: ReconMethod = .depth
    @AppStorage("depthScene") private var depthScene: DepthSplats.Scene = .mixed
    @AppStorage("maxTravel") private var maxTravel: Double = 0.5
    @AppStorage("highlightFill") private var highlightFill: Bool = false
    @AppStorage("fillMethod") private var fillMethod: FillMethod = .moebius
    @AppStorage("moebiusVariant") private var moebiusVariant: MoebiusVariant = .ftPlaces2
    @AppStorage("moebiusCrops") private var moebiusCrops: Int = 4
    @AppStorage("fillDepthMode") private var fillDepthMode: FillDepthMode = .estimated
    @AppStorage("worldStep") private var worldStep: Double = 0.75
    @State private var worldSourceID: UUID?
    @State private var plannedWorld: WorldBuilder.State?
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        NavigationStack {
            List {
                Section("Modello SHARP") {
                    if downloader.isInstalled {
                        Label("Modello pronto", systemImage: "checkmark.circle")
                    } else if downloader.isDownloading {
                        ProgressView(value: downloader.progress) {
                            Text("Scarico il modello…")
                        } currentValueLabel: {
                            Text("\(Int(downloader.progress * 100))% di 1,3 GB")
                        }
                        Text("Tieni l'app aperta, meglio con il Wi‑Fi.")
                            .font(.caption).foregroundStyle(.secondary)
                    } else {
                        Button {
                            downloader.start()
                        } label: {
                            Label("Scarica il modello (1,3 GB)", systemImage: "arrow.down.circle")
                        }
                        Text("Serve una volta sola. Servono circa 3 GB liberi. Cancella il vecchio modello da 2,7 GB e libera circa 5 GB.")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    if let error = downloader.error {
                        Text(error).font(.callout).foregroundStyle(.red)
                    }
                }

                Section("Modello Moebius") {
                    Picker("Variante", selection: $moebiusVariant) {
                        ForEach(MoebiusVariant.allCases) { variant in
                            Text(variant.label).tag(variant)
                        }
                    }
                    .disabled(model.isWorking || moebiusDownloader.downloading != nil)
                    if moebiusDownloader.installed.contains(moebiusVariant) {
                        Label("Modello pronto", systemImage: "checkmark.circle")
                    } else if moebiusDownloader.downloading == moebiusVariant {
                        ProgressView(value: moebiusDownloader.progress) {
                            Text("Scarico Moebius…")
                        } currentValueLabel: {
                            Text("\(Int(moebiusDownloader.progress * 100))% di \(moebiusVariant.sizeLabel)")
                        }
                    } else {
                        Button {
                            moebiusDownloader.start(moebiusVariant)
                        } label: {
                            Label("Scarica Moebius (\(moebiusVariant.sizeLabel))", systemImage: "arrow.down.circle")
                        }
                        .disabled(moebiusDownloader.downloading != nil)
                    }
                    if let error = moebiusDownloader.error {
                        Text(error).font(.callout).foregroundStyle(.red)
                    }
                    Text("AI generativa per ridipingere ciò che sta dietro gli oggetti (foto singola). ft_places2 è addestrata anche su Places2 (dataset solo per ricerca); pretrained è il modello base. Se il download si interrompe, premi di nuovo Scarica: riprende.")
                        .font(.caption).foregroundStyle(.secondary)
                }

                Section {
                    Picker("Ricostruzione", selection: $method) {
                        ForEach(ReconMethod.allCases) { choice in
                            Text(choice.label).tag(choice)
                        }
                    }
                    .disabled(model.isWorking)
                    if method == .depth {
                        Picker("Ambiente", selection: $depthScene) {
                            ForEach(DepthSplats.Scene.allCases) { scene in
                                Text(scene.label).tag(scene)
                            }
                        }
                        .disabled(model.isWorking)
                        Picker("Quanto ti muovi", selection: $maxTravel) {
                            Text("25 cm").tag(0.25)
                            Text("50 cm").tag(0.5)
                            Text("1 m").tag(1.0)
                        }
                        .disabled(model.isWorking)
                        Picker("Riempimento", selection: $fillMethod) {
                            ForEach(FillMethod.allCases) { choice in
                                Text(choice.label).tag(choice)
                            }
                        }
                        .disabled(model.isWorking)
                        if fillMethod == .moebius {
                            Picker("Ritagli Moebius", selection: $moebiusCrops) {
                                Text("1").tag(1)
                                Text("2").tag(2)
                                Text("4").tag(4)
                                Text("8").tag(8)
                            }
                            .disabled(model.isWorking)
                        }
                        Picker("Profondità del riempimento", selection: $fillDepthMode) {
                            Text("Liscia (v13)").tag(FillDepthMode.smooth)
                            Text("Stimata").tag(FillDepthMode.estimated)
                        }
                        .disabled(model.isWorking)
                    }
                    PhotosPicker(selection: $pickerItem,
                                 matching: .images,
                                 preferredItemEncoding: .current) {
                        Label("Scegli una foto", systemImage: "photo.stack")
                    }
                    .disabled(model.isWorking || (method == .sharp && !downloader.isInstalled))

                    HStack {
                        if model.isWorking { ProgressView().padding(.trailing, 6) }
                        Text(model.status).font(.callout)
                        if model.isWorking, let start = model.phaseStart {
                            Spacer()
                            TimelineView(.periodic(from: .now, by: 1)) { context in
                                // min:s, senza separatore delle migliaia ("26.737 s" sembrava 26 secondi).
                                let s = Int(context.date.timeIntervalSince(start))
                                Text(verbatim: s < 60 ? "\(s) s" : String(format: "%d:%02d", s / 60, s % 60))
                                    .font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                            }
                        }
                    }
                    if let error = model.lastError {
                        Text(error).font(.callout).foregroundStyle(.red)
                    }
                }

                worldSection

                Section("Cattura un ambiente") {
                    Button {
                        showCapture = true
                    } label: {
                        Label("Cattura ambiente (più scatti)", systemImage: "viewfinder")
                    }
                    .disabled(model.isWorking)
                    .fullScreenCover(isPresented: $showCapture) {
                        CaptureScreen(onFinish: { frames in
                            showCapture = false
                            Task { await model.processCapture(frames, maxSplats: captureDetail) }
                        }, onCancel: {
                            showCapture = false
                        })
                    }
                    Picker("Dettaglio", selection: $captureDetail) {
                        Text("Medio (2 M)").tag(2_000_000)
                        Text("Alto (4 M)").tag(4_000_000)
                    }
                    .disabled(model.isWorking)
                    Text("Stanze, oggetti o luoghi all'aperto. Inquadra i pallini bianchi tenendo fermo il telefono: diventano verdi e la foto viene scattata da sola. Poi cammina e guarda in giro: scatta anche quando cambi punto di vista. Serve il LiDAR; all'aperto rende bene entro una decina di metri. Se il visore va a scatti, usa il dettaglio Medio.")
                        .font(.caption).foregroundStyle(.secondary)
                }

                Section("Importa una scena") {
                    Button {
                        showImporter = true
                    } label: {
                        Label("Importa PLY / SPZ", systemImage: "square.and.arrow.down")
                    }
                    .disabled(model.isWorking)
                    Toggle("Gira la scena (convenzione OpenCV)", isOn: $importFlip)
                    Text("Da Sapling, Scaniverse o Postshot: esporta lo splat nell'app File, poi importalo qui. Se la scena appare capovolta, cambia l'interruttore e reimporta. Vale anche \"Splat da tenere\" qui sotto.")
                        .font(.caption).foregroundStyle(.secondary)
                }

                Section("Scene salvate") {
                    if model.scenes.isEmpty {
                        Text("Nessuna scena ancora.").foregroundStyle(.secondary)
                    }
                    ForEach(model.scenes) { scene in
                        Button {
                            model.open(scene)
                        } label: {
                            VStack(alignment: .leading) {
                                Text(scene.name)
                                Text("\(scene.splatCount) splat · \(scene.isSpatial ? "spaziale" : "normale")")
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                        }
                    }
                    .onDelete { offsets in
                        offsets.map { model.scenes[$0] }.forEach(model.delete)
                    }
                }

                Section("Impostazioni") {
                    Picker("Calcolo SHARP", selection: $compute) {
                        ForEach(ComputeChoice.allCases) { choice in
                            Text(choice.label).tag(choice)
                        }
                    }
                    .disabled(model.isWorking)
                    Picker("Splat da tenere", selection: $keepFraction) {
                        Text("25%").tag(0.25)
                        Text("50%").tag(0.5)
                        Text("100%").tag(1.0)
                    }
                    Picker("Risoluzione occhi", selection: $renderScale) {
                        Text("75%").tag(0.75)
                        Text("100%").tag(1.0)
                    }
                    Toggle("Movimento reale (ARKit)", isOn: $positionTracking)
                    Toggle("Guarda e pizzica", isOn: $pinchGesture)
                        .disabled(!positionTracking)
                    Toggle("Modello del collo", isOn: $neckModel)
                    Toggle("Evidenzia riempimento", isOn: $highlightFill)
                    Text("Visore: Google Cardboard V1. Nel visore: tocca lo schermo per ricentrare, tieni premuto per camminare in avanti, tocca con due dita per uscire. Il movimento reale usa la fotocamera posteriore: lasciala scoperta e stai in un ambiente illuminato. Guarda e pizzica: con la mano davanti alla fotocamera, pizzica e tieni per camminare dove guardi, pizzica due volte per ricentrare; il mirino diventa verde quando ti vede pizzicare.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            .navigationTitle("Splat Visore")
        }
        .onChange(of: pickerItem) { _, item in
            guard let item else { return }
            Task {
                switch method {
                case .depth:
                    var fill = FillModels.Settings()
                    fill.method = fillMethod
                    fill.variant = moebiusVariant
                    fill.moebiusCrops = moebiusCrops
                    fill.depthMode = fillDepthMode
                    await model.processDepth(item, scene: depthScene, maxTravel: maxTravel,
                                             highlightFill: highlightFill, fillSettings: fill)
                case .sharp:
                    await model.process(item, keepFraction: keepFraction, compute: compute)
                }
                pickerItem = nil
            }
        }
        .fileImporter(isPresented: $showImporter, allowedContentTypes: [.data]) { result in
            switch result {
            case .success(let url):
                Task {
                    await model.importFile(url, keepFraction: keepFraction, flipFromOpenCV: importFlip)
                }
            case .failure(let error):
                model.lastError = error.localizedDescription
            }
        }
        .onChange(of: scenePhase) { _, phase in
            // GPU non disponibile in background: "Crea mondo" si ferma e riprende al ritorno.
            model.worldControl.pause = phase != .active
        }
        .overlay {
            if model.nightMode {
                nightOverlay
            }
        }
        .confirmationDialog(plannedWorldTitle, isPresented: Binding(get: { plannedWorld != nil },
                                                                   set: { if !$0 { plannedWorld = nil } }),
                            titleVisibility: .visible) {
            Button("Avvia") {
                if let state = plannedWorld {
                    plannedWorld = nil
                    Task { await model.runWorld(state, isNew: true) }
                }
            }
            Button("Annulla", role: .cancel) { plannedWorld = nil }
        }
        .fullScreenCover(item: $model.activeScene) { scene in
            VRView(scene: scene, settings: currentSettings) {
                model.activeScene = nil
            }
            .ignoresSafeArea()
            .statusBarHidden()
            .persistentSystemOverlays(.hidden)
        }
    }

    /// Foto con i dati per "Crea mondo" (v15), dalla più recente.
    private var worldSources: [SavedScene] { model.scenes.filter { $0.hasBasis == true } }

    private var plannedWorldTitle: String {
        guard let state = plannedWorld else { return "" }
        let minutes = AppModel.worldEstimate(views: state.views.count) / 60
        return String(format: "%ld viste su una zona di %.1f m²%@: circa %.0f min. Tieni l'app aperta, meglio in carica.",
                      state.views.count, state.zone.area,
                      state.zone.fallback ? " (pavimento non trovato)" : "", max(1, minutes.rounded()))
    }

    @ViewBuilder
    private var worldSection: some View {
        Section("Crea mondo") {
            if model.isWorking, let progress = model.worldProgress {
                let remaining = Double(progress.total - progress.view + 1) * progress.secondsPerView
                VStack(alignment: .leading, spacing: 4) {
                    Text("Vista \(progress.view)/\(progress.total) — \(progress.phase.rawValue)")
                    ProgressView(value: Double(progress.view - 1), total: Double(max(progress.total, 1)))
                    Text(String(format: "Tempo stimato: %.0f min", max(1, (remaining / 60).rounded())))
                        .font(.caption).foregroundStyle(.secondary)
                }
                Toggle("Modalità notte", isOn: $model.nightMode)
                Button("Annulla (salva il mondo parziale)", role: .destructive) {
                    model.worldControl.cancel = true
                }
            } else if let pending = model.worldPending, !model.isWorking {
                Text("Mondo in sospeso da \(pending.sourceName): \(pending.next)/\(pending.views.count) viste.")
                Button {
                    Task { await model.runWorld(pending, isNew: false) }
                } label: {
                    Label("Riprendi il mondo", systemImage: "play.circle")
                }
                Button("Scarta il mondo in sospeso", role: .destructive) { model.discardWorld() }
            } else if worldSources.isEmpty {
                Text("Prima crea una foto 3D (Profondità): poi da quella foto si crea un mondo in cui camminare.")
                    .font(.caption).foregroundStyle(.secondary)
            } else {
                Picker("Foto", selection: Binding(get: { worldSourceID ?? worldSources.first?.id },
                                                  set: { worldSourceID = $0 })) {
                    ForEach(worldSources) { scene in
                        Text(scene.name).tag(Optional(scene.id))
                    }
                }
                Picker("Passo dei punti di vista", selection: $worldStep) {
                    Text("0,5 m").tag(0.5)
                    Text("0,75 m").tag(0.75)
                    Text("1 m").tag(1.0)
                }
                Button {
                    let id = worldSourceID ?? worldSources.first?.id
                    guard let scene = worldSources.first(where: { $0.id == id }) else { return }
                    plannedWorld = model.planWorld(scene, viewStep: worldStep, highlight: highlightFill,
                                                   variant: moebiusVariant)
                } label: {
                    Label("Crea mondo", systemImage: "globe.europe.africa")
                }
                .disabled(model.isWorking)
                Text("Ricostruisce dove ti puoi muovere: guarda la foto da punti di vista vicini e riempie solo i buchi chiusi dietro gli oggetti (Moebius). Dove la foto non dice nulla resta la nebbia. Lavoro lungo: app aperta, meglio in carica (Modalità notte).")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private var nightOverlay: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            VStack(spacing: 8) {
                if let progress = model.worldProgress {
                    Text("Vista \(progress.view)/\(progress.total)")
                } else {
                    Text(model.isWorking ? "…" : "Fatto")
                }
                Text("Tocca per uscire dalla modalità notte").font(.caption2)
            }
            .foregroundStyle(Color(white: 0.25))
        }
        .onTapGesture { model.nightMode = false }
    }

    private var currentSettings: ViewerSettings {
        var s = ViewerSettings()
        s.neckModel = neckModel
        s.positionTracking = positionTracking
        s.pinchGesture = pinchGesture
        s.renderScale = Float(renderScale)
        return s
    }
}
