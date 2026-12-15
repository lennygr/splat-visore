import CoreGraphics
import Foundation

/// Con cosa ridipingere le zone nascoste dietro gli oggetti.
enum FillMethod: String, CaseIterable, Identifiable {
    /// v16: Moebius se scaricato (FillModels passa a LaMa se la memoria non basta), altrimenti LaMa.
    case auto
    case lama
    case moebius

    var id: String { rawValue }

    var label: String {
        switch self {
        case .auto: return "Automatico"
        case .lama: return "LaMa"
        case .moebius: return "Moebius"
        }
    }

    /// Metodo effettivo per FillModels.
    func resolved(variant: MoebiusVariant) -> FillMethod {
        guard self == .auto else { return self }
        return variant.isInstalled ? .moebius : .lama
    }
}

/// Profondità della zona riempita.
enum FillDepthMode: String, CaseIterable, Identifiable {
    /// Push-pull dallo sfondo vicino (v13): liscia, appiattisce gli oggetti inventati dal riempimento.
    case smooth
    /// Depth Anything sull'immagine composta, allineato allo sfondo noto attorno a ogni zona.
    case estimated

    var id: String { rawValue }

    var label: String {
        switch self {
        case .smooth: return "liscia"
        case .estimated: return "stimata"
        }
    }
}

/// Modelli del riempimento (LaMa, Moebius, Depth Anything) e chi è caricato in memoria.
/// Regola: prima di Moebius si liberano Depth Anything e LaMa; Moebius si carica solo quando
/// serve e si libera alla fine (`finish`). Se Moebius non si carica o un ritaglio fallisce,
/// quel ritaglio va a LaMa e il motivo finisce nello stato.
final class FillModels: @unchecked Sendable {
    struct Settings {
        var method: FillMethod = .moebius
        var variant: MoebiusVariant = .ftPlaces2
        /// Ritagli al massimo per Moebius in tutta la foto (i più grandi); gli altri a LaMa.
        var moebiusCrops: Int = 4
        var depthMode: FillDepthMode = .estimated
        var steps: Int = 8
        var guidance: Float = 2
        var seed: UInt64 = 0
    }

    let settings: Settings
    /// Depth Anything: ripreso dall'AppModel e restituito alla fine (nil se è stato liberato).
    private(set) var depth: DepthModel?
    private(set) var lama: LaMaInpainter?
    private var lamaMissing = false
    private var moebius: MoebiusInpainter?
    private var moebiusFailure: String?

    // Diagnostica
    private(set) var moebiusUsed = 0
    private(set) var lamaUsed = 0
    private(set) var moebiusCropSeconds: [Double] = []
    private(set) var moebiusLoadSeconds: Double = 0
    private(set) var peakMB = 0
    private(set) var notes: [String] = []
    private(set) var estimatedZones = 0
    private(set) var totalZones = 0

    init(settings: Settings, depth: DepthModel?, lama: LaMaInpainter?) {
        self.settings = settings
        self.depth = depth
        self.lama = lama
        if settings.method == .moebius && !settings.variant.isInstalled {
            moebiusFailure = "Moebius \(settings.variant.rawValue) non scaricato"
            notes.append(moebiusFailure!)
        }
    }

    var usesMoebius: Bool { settings.method == .moebius && moebiusFailure == nil }

    /// Ritagli Moebius ancora disponibili.
    private var moebiusBudget: Int { usesMoebius ? max(0, settings.moebiusCrops - moebiusUsed) : 0 }

    func useLaMa() -> LaMaInpainter? {
        if lama == nil && !lamaMissing {
            lama = try? LaMaInpainter.load()
            lamaMissing = lama == nil
        }
        return lama
    }

    func useDepth() -> DepthModel? {
        if depth == nil { depth = try? DepthModel.load() }
        return depth
    }

    private func useMoebius() -> MoebiusInpainter? {
        if let moebius { return moebius }
        guard moebiusFailure == nil else { return nil }
        lama = nil
        depth = nil
        let start = Date()
        do {
            moebius = try MoebiusInpainter.load(variant: settings.variant, steps: settings.steps,
                                                guidance: settings.guidance, seed: settings.seed)
            moebiusLoadSeconds += Date().timeIntervalSince(start)
        } catch {
            moebiusFailure = "Moebius non caricato: \(error.localizedDescription)"
            notes.append(moebiusFailure!)
        }
        return moebius
    }

    /// Libera Moebius (fine della foto).
    func finish() {
        if let moebius { peakMB = max(peakMB, moebius.peakMB) }
        moebius?.unload()
        moebius = nil
    }

    /// Riempie la maschera: i ritagli più grandi (fino al tetto) a Moebius, gli altri a LaMa.
    /// Un ritaglio che nessun modello riesce a fare prende il colore allungato dello sfondo (`seed`).
    /// Lancia un errore solo se non è stato riempito nessun ritaglio.
    func inpaint(rgba: [UInt8], width w: Int, height h: Int, mask: [Bool], seed: [Int32]) throws -> (colors: [UInt8], crops: Int) {
        let modelMask = InpaintCrops.dilate(mask, width: w, height: h, steps: 3)
        // Con Moebius si accorpano i ritagli vicini (5% del lato lungo): meno passaggi lenti.
        let gap = usesMoebius ? max(w, h) / 20 : 0
        let crops = InpaintCrops.plan(mask: modelMask, width: w, height: h, gap: gap)
        let order = crops.indices.sorted { crops[$0].area > crops[$1].area }
        let forMoebius = Set(order.prefix(moebiusBudget))
        var result = rgba
        var filled = 0

        func withLaMa(_ crop: InpaintCrops.Crop) -> Bool {
            guard let lama = useLaMa() else { return false }
            do {
                try lama.fill(crop: crop, source: rgba, into: &result, width: w, height: h, mask: mask, modelMask: modelMask)
                lamaUsed += 1
                return true
            } catch {
                notes.append("LaMa non riuscito: \(error.localizedDescription)")
                return false
            }
        }

        func stretched(_ crop: InpaintCrops.Crop) {
            for y in crop.y0..<crop.y1 {
                for x in crop.x0..<crop.x1 where mask[y * w + x] {
                    let i = y * w + x
                    let j = Int(seed[i]) * 4
                    result[i * 4] = rgba[j]
                    result[i * 4 + 1] = rgba[j + 1]
                    result[i * 4 + 2] = rgba[j + 2]
                }
            }
        }

        // Prima LaMa (leggero), poi Moebius: così LaMa si libera una volta sola per strato.
        for i in crops.indices where !forMoebius.contains(i) {
            if withLaMa(crops[i]) { filled += 1 } else { stretched(crops[i]) }
        }
        for i in order where forMoebius.contains(i) {
            if let moebius = useMoebius() {
                let start = Date()
                do {
                    try moebius.fill(crop: crops[i], source: rgba, into: &result, width: w, height: h,
                                     mask: mask, modelMask: modelMask)
                    moebiusCropSeconds.append(Date().timeIntervalSince(start))
                    moebiusUsed += 1
                    filled += 1
                    peakMB = max(peakMB, moebius.peakMB)
                    continue
                } catch {
                    notes.append("Moebius non riuscito su un ritaglio: \(error.localizedDescription)")
                    // Memoria scarsa: niente altri tentativi in questa foto.
                    if let failure = error as? MoebiusInpainter.MoebiusFillError, case .lowMemory = failure {
                        moebiusFailure = "memoria"
                        finish()
                    }
                }
            }
            if withLaMa(crops[i]) { filled += 1 } else { stretched(crops[i]) }
        }
        if filled == 0 && !crops.isEmpty { throw LaMaInpainter.InpaintError.missing }
        return (result, crops.count)
    }

    /// Depth Anything sull'immagine composta (RGBA della griglia) -> disparità relativa sulla griglia.
    func estimateDisparity(rgba: [UInt8], width w: Int, height h: Int) -> [Float]? {
        guard let model = useDepth() else {
            notes.append("Depth Anything non caricato: profondità liscia")
            return nil
        }
        var data = rgba
        let image: CGImage? = data.withUnsafeMutableBytes { raw -> CGImage? in
            guard let context = CGContext(data: raw.baseAddress, width: w, height: h, bitsPerComponent: 8,
                                          bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
            return context.makeImage()
        }
        guard let image, let map = try? model.predict(image) else {
            notes.append("Depth Anything non riuscito sull'immagine composta: profondità liscia")
            return nil
        }
        return DepthSplats.sample(map, width: w, height: h)
    }

    func countZones(estimated: Int, total: Int) {
        estimatedZones += estimated
        totalZones += total
    }
}
