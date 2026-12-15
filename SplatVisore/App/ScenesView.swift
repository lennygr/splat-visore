import SwiftUI

/// v16: scene salvate in griglia con filtri; tocco = foglio azioni.
struct ScenesView: View {
    @EnvironmentObject private var model: AppModel
    @State private var filter: Filter = .all
    @State private var selected: SavedScene?
    @State private var renaming: SavedScene?
    @State private var newName = ""
    @State private var deleting: SavedScene?
    @State private var worldPlan: (scene: SavedScene, views: Int, area: Float)?

    enum Filter: String, CaseIterable, Identifiable {
        case all, photo, world, generated, capture, imported
        var id: String { rawValue }
        var label: String {
            switch self {
            case .all: return "Tutte"
            case .photo: return "Foto 3D"
            case .world: return "Mondi"
            case .generated: return "Generati"
            case .capture: return "Catture"
            case .imported: return "Importate"
            }
        }
        func matches(_ scene: SavedScene) -> Bool {
            switch self {
            case .all: return true
            case .photo: return scene.kind == .photo
            case .world: return scene.kind == .world
            case .generated: return scene.kind == .generated
            case .capture: return scene.kind == .capture
            case .imported: return scene.kind == .imported
            }
        }
    }

    private var visible: [SavedScene] { model.scenes.filter(filter.matches) }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 8) {
                            ForEach(Filter.allCases) { item in
                                Button(item.label) { filter = item }
                                    .font(.subheadline.weight(.semibold))
                                    .foregroundStyle(filter == item ? Theme.onAccent : Theme.text)
                                    .padding(.horizontal, 14)
                                    .frame(minHeight: 44)
                                    .background(filter == item ? Theme.accent : Theme.surface, in: Capsule())
                                    .overlay(Capsule().stroke(Theme.border, lineWidth: filter == item ? 0 : 1))
                                    .accessibilityAddTraits(filter == item ? .isSelected : [])
                            }
                        }
                    }
                    if visible.isEmpty {
                        Text(model.scenes.isEmpty ? "Nessuna scena ancora: creane una dalla scheda Crea." : "Nessuna scena di questo tipo.")
                            .font(.subheadline)
                            .foregroundStyle(Theme.secondary)
                            .padding(.top, 24)
                    }
                    LazyVGrid(columns: [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)], spacing: 12) {
                        ForEach(visible) { scene in
                            SceneTile(scene: scene)
                                .onTapGesture { selected = scene }
                                .accessibilityAddTraits(.isButton)
                        }
                    }
                }
                .padding(16)
            }
            .background(Theme.background.ignoresSafeArea())
            .navigationTitle("Scene")
        }
        .sheet(item: $selected) { scene in
            actions(scene)
                .presentationDetents([.medium])
                .presentationBackground(Theme.background)
                .preferredColorScheme(.dark)
        }
        .alert("Rinomina", isPresented: Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } })) {
            TextField("Nome", text: $newName)
            Button("Salva") {
                if let scene = renaming { model.rename(scene, to: newName) }
                renaming = nil
            }
            Button("Annulla", role: .cancel) { renaming = nil }
        }
        .confirmationDialog("Eliminare \"\(deleting?.name ?? "")\"?",
                            isPresented: Binding(get: { deleting != nil }, set: { if !$0 { deleting = nil } }),
                            titleVisibility: .visible) {
            Button("Elimina", role: .destructive) {
                if let scene = deleting { model.delete(scene) }
                deleting = nil
            }
            Button("Annulla", role: .cancel) { deleting = nil }
        }
        .confirmationDialog(worldPlanTitle,
                            isPresented: Binding(get: { worldPlan != nil }, set: { if !$0 { worldPlan = nil } }),
                            titleVisibility: .visible) {
            Button("Crea mondo") {
                if let plan = worldPlan {
                    worldPlan = nil
                    Task { await model.createWorld(from: plan.scene) }
                }
            }
            Button("Annulla", role: .cancel) { worldPlan = nil }
        }
    }

    private var worldPlanTitle: String {
        guard let plan = worldPlan else { return "" }
        return String(format: "%ld viste su %.1f m²: circa %@. App aperta, meglio in carica.", plan.views, plan.area,
                      durationText(AppModel.worldEstimate(views: plan.views)))
    }

    private func actions(_ scene: SavedScene) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(scene.name)
                .font(.title3.bold())
                .foregroundStyle(Theme.text)
            Text(SceneTile.caption(scene))
                .font(.subheadline)
                .foregroundStyle(Theme.secondary)
            Button("Apri nel visore") {
                selected = nil
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { model.open(scene) }
            }
            .buttonStyle(PrimaryButtonStyle())
            if scene.kind == .photo {
                Button("Crea mondo da questa") {
                    selected = nil
                    if let state = model.planWorld(scene) {
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) {
                            worldPlan = (scene, state.views.count, state.zone.area)
                        }
                    }
                }
                .buttonStyle(OutlineButtonStyle())
                .disabled(!scene.canMakeWorld || model.isWorking)
                if !scene.canMakeWorld {
                    Text("Foto precedente alla v15: rifai la foto 3D per creare il mondo.")
                        .font(.footnote)
                        .foregroundStyle(Theme.secondary)
                }
            }
            if scene.kind == .generated {
                Button("Rigenera (altra variante)") {
                    selected = nil
                    Task { await model.regenerate(scene) }
                }
                .buttonStyle(OutlineButtonStyle())
                .disabled(model.isWorking || scene.photoID.map { !SceneStore.canGenerate($0) } ?? true)
                if scene.photoID.map({ !SceneStore.canGenerate($0) }) ?? true {
                    Text("Serve la foto 3D di partenza: è stata eliminata.")
                        .font(.footnote)
                        .foregroundStyle(Theme.secondary)
                }
            }
            Button("Rinomina") {
                selected = nil
                newName = scene.name
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { renaming = scene }
            }
            .buttonStyle(OutlineButtonStyle())
            Button("Elimina") {
                selected = nil
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { deleting = scene }
            }
            .buttonStyle(OutlineButtonStyle(color: Theme.destructive))
            Spacer(minLength: 0)
        }
        .padding(20)
    }
}

/// Miniatura con etichetta del tipo, nome, "splat · data".
struct SceneTile: View {
    let scene: SavedScene
    @State private var image: UIImage?

    static func caption(_ scene: SavedScene) -> String {
        let date = scene.date.formatted(date: .abbreviated, time: .omitted)
        let count = scene.splatCount >= 1_000_000
            ? String(format: "%.1f M splat", Double(scene.splatCount) / 1_000_000)
            : String(format: "%ld mila splat", scene.splatCount / 1000)
        return "\(count) · \(date)"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ZStack(alignment: .topLeading) {
                Rectangle().fill(Theme.surface)
                if let image {
                    Image(uiImage: image)
                        .resizable()
                        .scaledToFill()
                        .accessibilityHidden(true)
                } else {
                    Image(systemName: "cube.transparent")
                        .font(.system(size: 30))
                        .foregroundStyle(Theme.secondary)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                BadgeLabel(text: scene.kind.label).padding(8)
            }
            .frame(height: 120)
            .frame(maxWidth: .infinity)
            .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).stroke(Theme.border, lineWidth: 1))
            Text(scene.name)
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(Theme.text)
                .lineLimit(2)
            Text(Self.caption(scene))
                .font(.caption)
                .foregroundStyle(Theme.secondary)
                .lineLimit(2)
        }
        .contentShape(Rectangle())
        .accessibilityElement(children: .combine)
        .accessibilityLabel("\(scene.kind.label), \(scene.name), \(Self.caption(scene))")
        .task(id: scene) {
            let id = scene.id
            image = await Task.detached(priority: .utility) { SceneStore.thumbnail(id) }.value
        }
    }
}
