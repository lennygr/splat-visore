import PhotosUI
import SwiftUI

struct ContentView: View {
    @StateObject private var model = AppModel()
    @State private var pickerItem: PhotosPickerItem?

    @AppStorage("keepFraction") private var keepFraction: Double = 0.5
    @AppStorage("neckModel") private var neckModel: Bool = true
    @AppStorage("renderScale") private var renderScale: Double = 1.0

    var body: some View {
        NavigationStack {
            List {
                Section {
                    PhotosPicker(selection: $pickerItem,
                                 matching: .images,
                                 preferredItemEncoding: .current) {
                        Label("Scegli una foto", systemImage: "photo.stack")
                    }
                    .disabled(model.isWorking)

                    HStack {
                        if model.isWorking { ProgressView().padding(.trailing, 6) }
                        Text(model.status).font(.callout)
                    }
                    if let error = model.lastError {
                        Text(error).font(.callout).foregroundStyle(.red)
                    }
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
                    Picker("Splat da tenere", selection: $keepFraction) {
                        Text("25%").tag(0.25)
                        Text("50%").tag(0.5)
                        Text("100%").tag(1.0)
                    }
                    Picker("Risoluzione occhi", selection: $renderScale) {
                        Text("75%").tag(0.75)
                        Text("100%").tag(1.0)
                    }
                    Toggle("Modello del collo", isOn: $neckModel)
                    Text("Visore: Google Cardboard V1. Nel visore: tocca lo schermo per ricentrare, tocca con due dita per uscire.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            .navigationTitle("Splat Visore")
        }
        .onChange(of: pickerItem) { _, item in
            guard let item else { return }
            Task {
                await model.process(item, keepFraction: keepFraction)
                pickerItem = nil
            }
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
        s.renderScale = Float(renderScale)
        return s
    }
}
