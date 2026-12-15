import SwiftUI

/// v16: impostazioni (chiavi UserDefaults della v15 invariate).
struct SettingsView: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var moebiusDownloader: MoebiusDownloader
    @AppStorage("neckModel") private var neckModel: Bool = true
    @AppStorage("positionTracking") private var positionTracking: Bool = true
    @AppStorage("pinchGesture") private var pinchGesture: Bool = true
    @AppStorage("renderScale") private var renderScale: Double = 1.0
    @AppStorage("moebiusVariant") private var moebiusVariant: MoebiusVariant = .ftPlaces2

    var body: some View {
        NavigationStack {
            List {
                Section("Visore e movimento") {
                    NavigationLink {
                        ViewerDetailView()
                    } label: {
                        LabeledContent("Visore", value: "Cardboard V1")
                    }
                    NavigationLink {
                        EyeResolutionView()
                    } label: {
                        LabeledContent("Risoluzione occhi", value: renderScale < 1 ? "75%" : "100%")
                    }
                    Toggle("Movimento reale (ARKit)", isOn: $positionTracking)
                    Toggle("Guarda e pizzica", isOn: $pinchGesture)
                        .disabled(!positionTracking)
                    Toggle("Modello del collo", isOn: $neckModel)
                }
                Section("Modelli AI") {
                    LabeledContent("Profondità (Depth Anything V2)", value: "Incluso")
                    LabeledContent("Riempimento rapido (LaMa)", value: "Incluso")
                    NavigationLink {
                        MoebiusDetailView()
                    } label: {
                        LabeledContent("Riempimento AI (Moebius)", value: moebiusState)
                    }
                }
                Section("Altro") {
                    NavigationLink("Avanzate") { AdvancedView() }
                    NavigationLink("Come si usa") { HowToView() }
                    NavigationLink("Licenze") { LicensesView() }
                }
            }
            .scrollContentBackground(.hidden)
            .background(Theme.background.ignoresSafeArea())
            .listRowBackground(Theme.surface)
            .tint(Theme.accent)
            .navigationTitle("Impostazioni")
        }
    }

    private var moebiusState: String {
        if moebiusDownloader.downloading == moebiusVariant {
            return "\(Int(moebiusDownloader.progress * 100))%"
        }
        return moebiusDownloader.installed.contains(moebiusVariant) ? "Scaricato · \(moebiusVariant.sizeLabel)"
            : "Da scaricare · \(moebiusVariant.sizeLabel)"
    }
}

struct ViewerDetailView: View {
    var body: some View {
        List {
            Section {
                LabeledContent("Modello", value: "Google Cardboard V1")
                LabeledContent("Campo visivo", value: "80° per occhio")
            } footer: {
                Text("Lascia scoperta la fotocamera posteriore per il movimento reale.")
            }
        }
        .scrollContentBackground(.hidden)
        .background(Theme.background.ignoresSafeArea())
        .navigationTitle("Visore")
    }
}

struct EyeResolutionView: View {
    @AppStorage("renderScale") private var renderScale: Double = 1.0

    var body: some View {
        List {
            Section {
                Picker("Risoluzione occhi", selection: $renderScale) {
                    Text("100% (nitida)").tag(1.0)
                    Text("75% (più fluida)").tag(0.75)
                }
                .pickerStyle(.inline)
                .labelsHidden()
            } footer: {
                Text("Se il visore va a scatti, prova 75%.")
            }
        }
        .scrollContentBackground(.hidden)
        .background(Theme.background.ignoresSafeArea())
        .navigationTitle("Risoluzione occhi")
    }
}

struct MoebiusDetailView: View {
    @EnvironmentObject private var moebiusDownloader: MoebiusDownloader
    @EnvironmentObject private var model: AppModel
    @AppStorage("moebiusVariant") private var moebiusVariant: MoebiusVariant = .ftPlaces2
    @State private var confirmDelete = false

    var body: some View {
        List {
            Section {
                Picker("Variante", selection: $moebiusVariant) {
                    ForEach(MoebiusVariant.allCases) { Text($0.label).tag($0) }
                }
                .disabled(model.isWorking || moebiusDownloader.downloading != nil)
                LabeledContent("Dimensione", value: moebiusVariant.sizeLabel)
                if moebiusDownloader.downloading == moebiusVariant {
                    ProgressView(value: moebiusDownloader.progress) {
                        Text("Scarico… \(Int(moebiusDownloader.progress * 100))%")
                    }
                } else if moebiusDownloader.installed.contains(moebiusVariant) {
                    Label("Scaricato", systemImage: "checkmark.circle.fill")
                        .foregroundStyle(Theme.ok)
                    Button("Elimina", role: .destructive) { confirmDelete = true }
                        .disabled(model.isWorking)
                } else {
                    Button {
                        moebiusDownloader.start(moebiusVariant)
                    } label: {
                        Label("Scarica", systemImage: "arrow.down.circle")
                    }
                    .disabled(moebiusDownloader.downloading != nil)
                }
                if let error = moebiusDownloader.error {
                    Text(error).font(.footnote).foregroundStyle(Theme.destructive)
                }
            } footer: {
                Text("Se il download si interrompe, premi di nuovo Scarica: riprende. ft_places2 è rifinita su un dataset di sola ricerca.")
            }
        }
        .scrollContentBackground(.hidden)
        .background(Theme.background.ignoresSafeArea())
        .navigationTitle("Moebius")
        .confirmationDialog("Eliminare Moebius \(moebiusVariant.rawValue)?", isPresented: $confirmDelete,
                            titleVisibility: .visible) {
            Button("Elimina", role: .destructive) { moebiusDownloader.remove(moebiusVariant) }
            Button("Annulla", role: .cancel) {}
        }
    }
}

struct AdvancedView: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var downloader: ModelDownloader
    @AppStorage("fillMethod") private var fillMethod: FillMethod = .auto
    @AppStorage("moebiusCrops") private var moebiusCrops: Int = 4
    @AppStorage("fillDepthMode") private var fillDepthMode: FillDepthMode = .estimated
    @AppStorage("maxTravel") private var maxTravel: Double = 0.5
    @AppStorage("worldStep") private var worldStep: Double = 0.75
    @AppStorage("keepFraction") private var keepFraction: Double = 0.5
    @AppStorage("highlightFill") private var highlightFill: Bool = false
    @AppStorage("method") private var method: ReconMethod = .depth
    @AppStorage("compute") private var compute: ComputeChoice = .cpuOnly
    @AppStorage("captureDetail") private var captureDetail: Int = 4_000_000
    @AppStorage("importFlip") private var importFlip: Bool = true

    var body: some View {
        List {
            Section {
                Text("I valori consigliati vanno bene quasi sempre: cambiali solo per fare prove.")
                    .font(.footnote)
                    .foregroundStyle(Theme.secondary)
            }
            Section("Ricostruzione") {
                Picker("Riempimento", selection: $fillMethod) {
                    ForEach(FillMethod.allCases) { Text($0.label).tag($0) }
                }
                Picker("Ritagli Moebius", selection: $moebiusCrops) {
                    ForEach([1, 2, 4, 8], id: \.self) { Text("\($0)").tag($0) }
                }
                Picker("Profondità del riempimento", selection: $fillDepthMode) {
                    Text("Liscia").tag(FillDepthMode.smooth)
                    Text("Stimata").tag(FillDepthMode.estimated)
                }
                Picker("Quanto ti muovi", selection: $maxTravel) {
                    Text("25 cm").tag(0.25)
                    Text("50 cm").tag(0.5)
                    Text("1 m").tag(1.0)
                }
                Picker("Passo del mondo", selection: $worldStep) {
                    Text("0,5 m").tag(0.5)
                    Text("0,75 m").tag(0.75)
                    Text("1 m").tag(1.0)
                }
                Picker("Splat da tenere", selection: $keepFraction) {
                    Text("25%").tag(0.25)
                    Text("50%").tag(0.5)
                    Text("100%").tag(1.0)
                }
                Picker("Dettaglio della cattura", selection: $captureDetail) {
                    Text("Medio (2 M)").tag(2_000_000)
                    Text("Alto (4 M)").tag(4_000_000)
                }
                Toggle("Importa girata (OpenCV)", isOn: $importFlip)
            }
            .disabled(model.isWorking)
            Section("Prove") {
                Toggle("Evidenzia riempimento", isOn: $highlightFill)
                Toggle(isOn: Binding(get: { method == .sharp }, set: { method = $0 ? .sharp : .depth })) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("SHARP (sperimentale)")
                        Text("Solo ricerca: escluso dalla versione in vendita")
                            .font(.footnote)
                            .foregroundStyle(Theme.secondary)
                    }
                }
                if method == .sharp {
                    Picker("Calcolo SHARP", selection: $compute) {
                        ForEach(ComputeChoice.allCases) { Text($0.label).tag($0) }
                    }
                    if downloader.isInstalled {
                        Label("Modello SHARP pronto", systemImage: "checkmark.circle")
                    } else if downloader.isDownloading {
                        ProgressView(value: downloader.progress) { Text("Scarico SHARP (1,3 GB)…") }
                    } else {
                        Button("Scarica SHARP (1,3 GB)") { downloader.start() }
                    }
                }
            }
            .disabled(model.isWorking)
            Section {
                Button("Ripristina valori consigliati") { reset() }
                    .disabled(model.isWorking)
            }
        }
        .scrollContentBackground(.hidden)
        .background(Theme.background.ignoresSafeArea())
        .navigationTitle("Avanzate")
    }

    private func reset() {
        fillMethod = .auto
        moebiusCrops = 4
        fillDepthMode = .estimated
        maxTravel = 0.5
        worldStep = 0.75
        keepFraction = 0.5
        highlightFill = false
        method = .depth
        compute = .cpuOnly
        captureDetail = 4_000_000
        importFlip = true
    }
}

struct HowToView: View {
    private let steps: [(String, String)] = [
        ("1.square.fill", "Crea: scegli Foto 3D, Mondo dalla foto o Cattura ambiente."),
        ("2.square.fill", "Scegli la foto e l'Ambiente (Auto va bene quasi sempre)."),
        ("3.square.fill", "Aspetta la fine con l'app aperta; i mondi lunghi anche in carica."),
        ("4.square.fill", "Apri nel visore e metti il telefono nel Cardboard."),
    ]
    private let gestures: [(String, String)] = [
        ("hand.tap", "Tocco: ricentra la vista."),
        ("hand.point.up.left", "Tieni premuto: cammini in avanti."),
        ("hand.tap.fill", "Tocco con due dita: esci."),
        ("hand.pinch", "Pizzica e tieni davanti alla fotocamera: cammini dove guardi; due pizzichi: ricentra."),
    ]

    var body: some View {
        List {
            Section("Passi") {
                ForEach(steps, id: \.1) { Label($0.1, systemImage: $0.0) }
            }
            Section("Nel visore") {
                ForEach(gestures, id: \.1) { Label($0.1, systemImage: $0.0) }
            }
        }
        .scrollContentBackground(.hidden)
        .background(Theme.background.ignoresSafeArea())
        .navigationTitle("Come si usa")
    }
}

struct LicensesView: View {
    private var text: String {
        guard let url = Bundle.main.url(forResource: "NOTICE", withExtension: "md"),
              let text = try? String(contentsOf: url, encoding: .utf8) else { return "Crediti non trovati." }
        return text
    }

    var body: some View {
        ScrollView {
            Text(text)
                .font(.footnote)
                .foregroundStyle(Theme.text)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(16)
        }
        .background(Theme.background.ignoresSafeArea())
        .navigationTitle("Licenze")
    }
}
