import SwiftUI

/// v16: avanzamento a schermo intero (foto 3D, mondo, cattura, importazione) con le fasi vere.
struct ProgressScreen: View {
    @EnvironmentObject private var model: AppModel
    @State private var showDetail = false

    var body: some View {
        ZStack {
            Theme.background.ignoresSafeArea()
            if let job = model.job {
                content(job)
            }
            if model.nightMode {
                nightOverlay
            }
        }
    }

    private func content(_ job: Job) -> some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(job.title)
                            .font(.largeTitle.bold())
                            .foregroundStyle(Theme.text)
                        Text(job.subtitle)
                            .font(.subheadline)
                            .foregroundStyle(Theme.secondary)
                    }
                    TimelineView(.periodic(from: .now, by: 1)) { context in
                        previewCard(job, now: context.date)
                    }
                    Card(padding: 4) {
                        VStack(spacing: 0) {
                            ForEach(job.steps) { step in
                                stepRow(step)
                                if step.id != job.steps.last?.id {
                                    Divider().overlay(Theme.border)
                                }
                            }
                        }
                    }
                    if job.isRunning {
                        TimelineView(.periodic(from: .now, by: 1)) { context in
                            Text("Tempo rimasto circa \(durationText(job.remaining(now: context.date)))")
                                .font(.subheadline)
                                .foregroundStyle(Theme.secondary)
                        }
                        Card {
                            VStack(alignment: .leading, spacing: 6) {
                                Toggle("Modalità notte", isOn: $model.nightMode)
                                    .foregroundStyle(Theme.text)
                                    .tint(Theme.accent)
                                    .frame(minHeight: 44)
                                Text("Se esci dall'app il lavoro va in pausa e riprende al ritorno")
                                    .font(.footnote)
                                    .foregroundStyle(Theme.secondary)
                            }
                        }
                    }
                    if let error = job.error {
                        Text(error).font(.callout).foregroundStyle(Theme.destructive)
                    }
                    if !job.isRunning && !job.detail.isEmpty {
                        DisclosureGroup("Dettagli", isExpanded: $showDetail) {
                            Text(job.detail)
                                .font(.footnote)
                                .foregroundStyle(Theme.secondary)
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .tint(Theme.secondary)
                        .foregroundStyle(Theme.text)
                    }
                }
                .padding(16)
            }
            VStack(spacing: 10) {
                if job.isRunning {
                    Button("Annulla") { model.cancelJob() }
                        .buttonStyle(OutlineButtonStyle(color: Theme.destructive))
                } else {
                    if let scene = job.finished {
                        Button("Apri nel visore") {
                            // Prima si chiude l'avanzamento, poi si apre il visore (due schermi interi).
                            let model = model
                            model.job = nil
                            DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) { model.open(scene) }
                        }
                        .buttonStyle(PrimaryButtonStyle())
                    }
                    Button("Fatto") { model.closeJob() }
                        .buttonStyle(OutlineButtonStyle())
                }
            }
            .padding(16)
        }
    }

    private func previewCard(_ job: Job, now: Date) -> some View {
        let fraction = job.fraction(now: now)
        return VStack(alignment: .leading, spacing: 10) {
            ZStack {
                RoundedRectangle(cornerRadius: Theme.largeCorner, style: .continuous).fill(Theme.surface)
                if let preview = job.preview {
                    Image(uiImage: preview)
                        .resizable()
                        .scaledToFill()
                        .accessibilityHidden(true)
                } else {
                    Image(systemName: "cube.transparent")
                        .font(.system(size: 44))
                        .foregroundStyle(Theme.secondary)
                }
            }
            .frame(height: 180)
            .frame(maxWidth: .infinity)
            .clipShape(RoundedRectangle(cornerRadius: Theme.largeCorner, style: .continuous))
            HStack(spacing: 10) {
                ProgressView(value: fraction)
                    .tint(job.error == nil ? Theme.accent : Theme.destructive)
                Text("\(Int((fraction * 100).rounded()))%")
                    .font(.subheadline.monospacedDigit())
                    .foregroundStyle(Theme.text)
            }
            .accessibilityElement(children: .combine)
            .accessibilityLabel("Avanzamento \(Int((fraction * 100).rounded())) per cento")
        }
    }

    private func stepRow(_ step: JobStep) -> some View {
        HStack(spacing: 12) {
            Group {
                switch step.state {
                case .done:
                    Image(systemName: "checkmark.circle.fill").foregroundStyle(Theme.ok)
                case .running:
                    ProgressView().tint(Theme.accent)
                case .pending:
                    Image(systemName: "circle").foregroundStyle(Theme.border)
                }
            }
            .frame(width: 24)
            .accessibilityHidden(true)
            Text(step.name)
                .font(.subheadline)
                .foregroundStyle(step.state == .pending ? Theme.secondary : Theme.text)
            Spacer()
            Group {
                switch step.state {
                case .done:
                    Text(step.seconds.map { durationText($0) } ?? "")
                case .running:
                    Text(step.counter ?? "in corso")
                case .pending:
                    Text("da fare")
                }
            }
            .font(.footnote.monospacedDigit())
            .foregroundStyle(Theme.secondary)
        }
        .padding(.horizontal, 12)
        .frame(minHeight: 48)
        .accessibilityElement(children: .combine)
        .accessibilityValue(step.state == .done ? "fatta" : step.state == .running ? "in corso" : "da fare")
    }

    private var nightOverlay: some View {
        ZStack {
            Color.black.ignoresSafeArea()
            VStack(spacing: 8) {
                if let job = model.job {
                    TimelineView(.periodic(from: .now, by: 5)) { context in
                        Text(job.isRunning ? "\(Int((job.fraction(now: context.date) * 100).rounded()))%" : "Fatto")
                    }
                }
                Text("Tocca per uscire dalla modalità notte").font(.caption2)
            }
            .foregroundStyle(Color(white: 0.25))
        }
        .onTapGesture { model.nightMode = false }
    }
}
