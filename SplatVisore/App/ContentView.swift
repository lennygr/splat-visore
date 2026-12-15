import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

/// v16: radice dell'app: tre schede (Crea, Scene, Impostazioni), avanzamento e visore a schermo intero.
struct ContentView: View {
    @StateObject private var model = AppModel()
    @StateObject private var downloader = ModelDownloader()
    @StateObject private var moebiusDownloader = MoebiusDownloader()
    @Environment(\.scenePhase) private var scenePhase

    @AppStorage("neckModel") private var neckModel: Bool = true
    @AppStorage("positionTracking") private var positionTracking: Bool = true
    @AppStorage("pinchGesture") private var pinchGesture: Bool = true
    @AppStorage("renderScale") private var renderScale: Double = 1.0

    @State private var tab = 0

    var body: some View {
        TabView(selection: $tab) {
            CreateView(goToScenes: { tab = 1 })
                .tabItem { Label("Crea", systemImage: "plus.circle") }
                .tag(0)
            ScenesView()
                .tabItem { Label("Scene", systemImage: "square.grid.2x2") }
                .tag(1)
            SettingsView()
                .tabItem { Label("Impostazioni", systemImage: "gearshape") }
                .tag(2)
        }
        .tint(Theme.accent)
        .preferredColorScheme(.dark)
        .environmentObject(model)
        .environmentObject(downloader)
        .environmentObject(moebiusDownloader)
        .onAppear(perform: styleBars)
        .onChange(of: scenePhase) { _, phase in
            // GPU non disponibile in background: "Crea mondo" si ferma e riprende al ritorno.
            model.worldControl.pause = phase != .active
        }
        .fullScreenCover(isPresented: Binding(get: { model.job != nil && model.activeScene == nil },
                                              set: { if !$0 { model.closeJob() } })) {
            ProgressScreen()
                .environmentObject(model)
                .preferredColorScheme(.dark)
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

    private var currentSettings: ViewerSettings {
        var s = ViewerSettings()
        s.neckModel = neckModel
        s.positionTracking = positionTracking
        s.pinchGesture = pinchGesture
        s.renderScale = Float(renderScale)
        return s
    }

    private func styleBars() {
        let tabBar = UITabBarAppearance()
        tabBar.configureWithOpaqueBackground()
        tabBar.backgroundColor = UIColor(Theme.background)
        UITabBar.appearance().standardAppearance = tabBar
        UITabBar.appearance().scrollEdgeAppearance = tabBar
        let nav = UINavigationBarAppearance()
        nav.configureWithOpaqueBackground()
        nav.backgroundColor = UIColor(Theme.background)
        nav.shadowColor = .clear
        nav.titleTextAttributes = [.foregroundColor: UIColor(Theme.text)]
        nav.largeTitleTextAttributes = [.foregroundColor: UIColor(Theme.text)]
        UINavigationBar.appearance().standardAppearance = nav
        UINavigationBar.appearance().scrollEdgeAppearance = nav
        UINavigationBar.appearance().compactAppearance = nav
    }
}

// MARK: - Crea

struct CreateView: View {
    @EnvironmentObject private var model: AppModel
    let goToScenes: () -> Void
    @State private var flow: PhotoFlowKind?
    @State private var showCapture = false
    @State private var showImporter = false

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    Text("Scegli cosa trasformare in 3D")
                        .font(.subheadline)
                        .foregroundStyle(Theme.secondary)
                    if let pending = model.worldPending, !model.isWorking {
                        pendingCard(pending)
                    }
                    if let pending = model.genPending, !model.isWorking {
                        generatedCard(pending)
                    }
                    CreateCard(icon: "cube.transparent", title: "Foto 3D",
                               subtitle: "Da una foto o una foto spaziale.") { flow = .photo }
                    CreateCard(icon: "figure.walk", title: "Mondo dalla foto",
                               subtitle: "Cammini dove la foto mostra; il resto è nebbia.") { flow = .world }
                    CreateCard(icon: "globe.europe.africa", title: "Genera mondo",
                               subtitle: "L'AI completa a 360° ciò che la foto non mostra.",
                               badge: "NUOVO") { flow = .generate }
                    CreateCard(icon: "viewfinder", title: "Cattura ambiente",
                               subtitle: "Più scatti guidati con il LiDAR.") { showCapture = true }
                    Button {
                        showImporter = true
                    } label: {
                        Label("Importa PLY / SPZ", systemImage: "square.and.arrow.down")
                    }
                    .buttonStyle(OutlineButtonStyle())
                    .padding(.top, 4)
                    if let error = model.lastError, model.job == nil {
                        Text(error).font(.footnote).foregroundStyle(Theme.destructive)
                    }
                }
                .padding(16)
            }
            .background(Theme.background.ignoresSafeArea())
            .navigationTitle("Crea")
            .navigationDestination(item: $flow) { kind in
                PhotoFlowView(kind: kind)
            }
        }
        .fullScreenCover(isPresented: $showCapture) {
            CaptureScreen(onFinish: { frames in
                showCapture = false
                Task { await model.processCapture(frames) }
            }, onCancel: {
                showCapture = false
            })
        }
        .fileImporter(isPresented: $showImporter, allowedContentTypes: [.data]) { result in
            switch result {
            case .success(let url):
                Task { await model.importFile(url) }
            case .failure(let error):
                model.lastError = error.localizedDescription
            }
        }
    }

    private func pendingCard(_ pending: WorldBuilder.State) -> some View {
        Card {
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Mondo in sospeso")
                        .font(.headline)
                        .foregroundStyle(Theme.text)
                    Text("\(pending.sourceName) · vista \(min(pending.next + 1, pending.views.count)) di \(pending.views.count)")
                        .font(.subheadline)
                        .foregroundStyle(Theme.secondary)
                }
                Spacer()
                Button("Riprendi") {
                    Task { await model.resumeWorld() }
                }
                .font(.headline)
                .foregroundStyle(Theme.onAccent)
                .padding(.horizontal, 16)
                .frame(minHeight: 44)
                .background(Theme.accent, in: Capsule())
            }
        }
        .contextMenu {
            Button("Scarta il mondo in sospeso", role: .destructive) { model.discardWorld() }
        }
        .accessibilityElement(children: .combine)
    }

    /// v17: "Genera mondo" in sospeso (panorama o profondità).
    private func generatedCard(_ pending: WorldGenerator.State) -> some View {
        let total = WorldGenerator.tilePlan().count
        let place = pending.stage == "color" ? "panorama \(min(pending.planNext + 1, total))/\(total)" : "profondità e splat"
        return Card {
            HStack(spacing: 12) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Mondo generato in sospeso")
                        .font(.headline)
                        .foregroundStyle(Theme.text)
                    Text("\(pending.photoName) · \(place)")
                        .font(.subheadline)
                        .foregroundStyle(Theme.secondary)
                }
                Spacer()
                Button("Riprendi") {
                    Task { await model.resumeGenerated() }
                }
                .font(.headline)
                .foregroundStyle(Theme.onAccent)
                .padding(.horizontal, 16)
                .frame(minHeight: 44)
                .background(Theme.accent, in: Capsule())
            }
        }
        .contextMenu {
            Button("Scarta il mondo in sospeso", role: .destructive) { model.discardGenerated() }
        }
        .accessibilityElement(children: .combine)
    }
}

/// Scheda grande della schermata Crea.
struct CreateCard: View {
    let icon: String
    let title: String
    let subtitle: String
    var badge: String? = nil
    var comingSoon = false
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 14) {
                Image(systemName: icon)
                    .font(.system(size: 26, weight: .semibold))
                    .foregroundStyle(comingSoon ? Theme.secondary : Theme.accent)
                    .frame(width: 48, height: 48)
                    .background(Theme.accent.opacity(comingSoon ? 0.06 : 0.12),
                                in: RoundedRectangle(cornerRadius: 14, style: .continuous))
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 8) {
                        Text(title)
                            .font(.headline)
                            .foregroundStyle(comingSoon ? Theme.secondary : Theme.text)
                        if let badge {
                            BadgeLabel(text: badge, color: Theme.onAccent, background: Theme.new)
                        }
                    }
                    Text(comingSoon ? "In arrivo" : subtitle)
                        .font(.subheadline)
                        .foregroundStyle(Theme.secondary)
                        .multilineTextAlignment(.leading)
                    if comingSoon {
                        Text(subtitle)
                            .font(.footnote)
                            .foregroundStyle(Theme.secondary.opacity(0.7))
                            .multilineTextAlignment(.leading)
                    }
                }
                Spacer(minLength: 0)
                if !comingSoon {
                    Image(systemName: "chevron.right")
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(Theme.secondary)
                        .accessibilityHidden(true)
                }
            }
            .padding(16)
            .frame(maxWidth: .infinity, minHeight: 80, alignment: .leading)
            .background(Theme.surface, in: RoundedRectangle(cornerRadius: Theme.largeCorner, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: Theme.largeCorner, style: .continuous).stroke(Theme.border, lineWidth: 1))
            .opacity(comingSoon ? 0.7 : 1)
        }
        .buttonStyle(.plain)
        .disabled(comingSoon)
        .accessibilityElement(children: .combine)
        .accessibilityHint(comingSoon ? "In arrivo" : subtitle)
    }
}
