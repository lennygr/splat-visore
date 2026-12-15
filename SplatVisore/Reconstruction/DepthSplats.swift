import CoreGraphics
import Foundation
import Metal
import MetalSplatter
import simd
import SplatIO

/// Foto + mappa di profondità -> una gaussiana per pixel (ricostruzione "foto 3D", senza SHARP).
///
/// - La disparità di Depth Anything è relativa (scala e spostamento ignoti): la riportiamo
///   tra una distanza minima e una massima scelte dall'utente ("Ambiente").
/// - Bordi: dove la profondità salta, i pixel intermedi (che creerebbero "strisciate" tra
///   primo piano e sfondo) vengono agganciati al lato più vicino.
/// - Ogni gaussiana è un disco rivolto alla fotocamera, grande quanto il pixel a quella
///   distanza, con un po' di sovrapposizione per non lasciare fessure.
/// - Coordinate come GaussianConversion: OpenCV -> y su, avanti = -z, scala ×10.
enum DepthSplats {
    enum Scene: String, CaseIterable, Identifiable {
        case indoor, mixed, outdoor
        /// v16: montagne e orizzonte lontano (strato vicino 2–200 m, il resto nello strato lontano).
        case landscape

        var id: String { rawValue }

        var label: String {
            switch self {
            case .indoor: return "Interno"
            case .mixed: return "Misto"
            case .outdoor: return "Esterno"
            case .landscape: return "Paesaggio"
            }
        }

        /// Distanza minima e massima della scena in metri.
        var range: (near: Float, far: Float) {
            switch self {
            case .indoor: return (0.7, 6)
            case .mixed: return (1, 15)
            case .outdoor: return (1.5, 50)
            case .landscape: return (2, 2000)
            }
        }

        /// v16: oltre questa distanza (metri) gli splat vanno nello strato lontano, col cielo
        /// (tools/landscape_test.py FAR_THRESHOLD). nil = niente strato lontano.
        var farThreshold: Float? {
            switch self {
            case .landscape: return 200
            case .outdoor: return 150
            case .indoor, .mixed: return nil
            }
        }
    }

    // Parametri v16 (tools/landscape_test.py, stessi nomi).
    static let skinJump: Float = 0.06
    static let jumpRatio: Float = 3
    static let snapJump: Float = 0.10
    static let normalRadius = 3
    static let maxStretch: Float = 4
    /// Sotto quest'angolo tra normale e raggio il disco resta rivolto alla camera.
    static let tangentMinAngle: Float = 60
    static let skyDisparity: Float = 0.01
    static let farDepth: Float = 300
    static let extRadius: Float = 450
    static let extStep: Float = 1
    static let extSide: Float = 40
    static let extFogDegrees: Float = 10
    static let autoSky: Float = 0.05
    static let autoHorizon: Float = 0.05

    /// v16: fasi per l'avanzamento.
    enum Phase {
        case layers
        case splats
    }

    struct Settings {
        var scene: Scene = .mixed
        /// v15: griglia alla risoluzione della foto (fino a 2048 di lato lungo, ~3,1 milioni di pixel).
        var longSide: Int = 2048
        /// Pixel massimi della griglia (sotto il tetto di memoria).
        var maxGridPixels: Int = 3_200_000
        /// Splat massimi in tutto (visibili + strati nascosti); oltre, gli strati vanno a passo 2×2.
        var maxSplats: Int = 4_500_000
        /// Raggio (sigma) del disco rispetto all'impronta del pixel (tools/world_test.py: 0,6).
        var discRadius: Float = 0.6
        /// Unità del mondo per metro.
        var worldScale: Float = 10
        /// Quanto ci si sposta al massimo con la testa (metri): decide quanto sfondo ricostruire.
        var maxTravel: Float = 0.5
        /// Strati nascosti al massimo (es. persona davanti a una sedia davanti a una parete = 2).
        var maxLayers: Int = 2
        /// Colora di magenta gli splat degli strati nascosti (diagnostica).
        var highlightFill: Bool = false
    }

    /// Tempi delle fasi del riempimento (secondi).
    struct Timings {
        var rings: Double = 0
        var depth: Double = 0
        /// Colori del riempimento (LaMa e/o Moebius).
        var lama: Double = 0
        /// Profondità stimata: Depth Anything sull'immagine composta + allineamento.
        var estimate: Double = 0
        var splats: Double = 0
    }

    enum DepthSplatError: LocalizedError {
        case cannotDraw
        var errorDescription: String? { "Non riesco a leggere i colori della foto." }
    }

    struct Output {
        let buffer: MetalBuffer<EncodedSplatPoint>
        /// Splat di ogni strato nascosto (dietro i bordi degli oggetti), dal più vicino.
        let layerSplats: [Int]
        /// Ritagli ridipinti (tutti gli strati, LaMa + Moebius).
        let lamaCrops: Int
        /// true se i colori dello sfondo sono stati ridipinti da un modello.
        let inpainted: Bool
        /// Passo degli strati nascosti (2 = un pixel su quattro, per il tetto di splat).
        let hiddenStep: Int
        let timings: Timings
        /// Dati della foto per "Crea mondo" (profondità della griglia, focale, pavimento, nebbia).
        let basis: PhotoBasis
        /// Splat scartati perché "a pelle" (quasi paralleli al raggio della foto).
        let skinCount: Int
        /// Splat del pavimento stesi lungo il pavimento.
        let floorCount: Int
        /// v16: strato lontano (cielo, montagne, estensione oltre i bordi della foto) e suoi conteggi.
        let far: MetalBuffer<EncodedSplatPoint>?
        let farPixels: Int
        let extensionCells: Int
        let skyPixels: Int
        /// v16: splat stesi sul piano tangente (pendenze viste di sbieco).
        let tangentCount: Int

        var background: Int { layerSplats.reduce(0, +) }
    }

    /// Quello che serve a "Crea mondo" della foto: profondità della griglia (metri, prima dello scarto
    /// delle pelli), focale in pixel della griglia, pavimento e colore di nebbia (sRGB 0–1).
    struct PhotoBasis {
        var width: Int
        var height: Int
        var focal: Float
        var depth: [Float]
        var floor: FloorPlane?
        var fogColor: SIMD3<Float>
        var scene: Scene
        /// v17: colori della griglia (RGBA 8 bit) e disparità metrica (1/m) del "cielo" (t = skyDisparity),
        /// per "Genera mondo".
        var rgba: [UInt8] = []
        var skyInverse: Float = 0
    }

    /// Uno strato nascosto: zona da ricostruire, profondità e colori dello sfondo dietro.
    struct Layer {
        var mask: [Bool]
        var depth: [Float]
        var colors: [UInt8]
        var count: Int
        var crops: Int
        var inpainted: Bool
    }

    /// - metric: allineamento in metri dalla coppia stereo (se nil, si usa `settings.scene`).
    /// - fill: modelli per i colori (e la profondità stimata) dietro gli oggetti
    ///   (se nil, si allunga il colore dello sfondo e la profondità è liscia).
    static func makeSplatBuffer(image: CGImage,
                                focalLengthPixels: Double,
                                depth: DepthMap,
                                settings: Settings,
                                metric: StereoDepth.Fit? = nil,
                                fill: FillModels? = nil,
                                device: MTLDevice,
                                progress: ((Phase) -> Void)? = nil) throws -> Output {
        let scale = min(1, Double(settings.longSide) / Double(max(image.width, image.height)),
                        (Double(settings.maxGridPixels) / Double(image.width * image.height)).squareRoot())
        let gw = max(2, Int((Double(image.width) * scale).rounded()))
        let gh = max(2, Int((Double(image.height) * scale).rounded()))
        let focal = Float((focalLengthPixels > 0 ? focalLengthPixels : 0.8 * Double(max(image.width, image.height))) * scale)

        let rgba = try colors(image, width: gw, height: gh)
        // v15: disparità ingrandita guidata dal colore (i salti cadono sui bordi veri della foto).
        let guided = guidedDisparity(depth, rgba: rgba, width: gw, height: gh)
        var z = metricDepth(depth, guided: guided, width: gw, height: gh, scene: settings.scene, metric: metric)
        // v16: cielo e oltre la soglia -> strato lontano (poi z = 0 nello strato vicino).
        let bounds = disparityBounds(depth)
        var far = [Bool](repeating: false, count: gw * gh)
        var skyPixels = 0
        if let threshold = settings.scene.farThreshold {
            let t = guided.map { v -> Float in
                let d = v.isFinite ? v : bounds.lo
                return min(max((d - bounds.lo) / (bounds.hi - bounds.lo), 0), 1)
            }
            let sky = skyMask(t, width: gw, height: gh)
            for i in 0..<(gw * gh) where sky[i] || z[i] > threshold {
                far[i] = true
                if sky[i] { skyPixels += 1 }
            }
        }
        // v16: i pixel "volanti" vanno al lato più vicino solo vicino ai salti di disparità
        // (non sulle pendenze continue, dove la disparità cambia in modo lineare).
        var edges = depthEdges(z, width: gw, height: gh)
        snapEdges(&z, width: gw, height: gh, radius: 2, near: edgePixels(edges, width: gw, height: gh))
        for i in 0..<(gw * gh) where far[i] { z[i] = 0 }
        edges = depthEdges(z, width: gw, height: gh)

        // Pavimento (RANSAC), splat "a pelle" (solo sui salti) e normali delle superfici.
        let floor = FloorPlane.detect(z: z, width: gw, height: gh, focal: focal)
        let floorMask = floor?.inliers(z: z, width: gw, height: gh, focal: focal)
            ?? [Bool](repeating: false, count: gw * gh)
        let skin = skinMask(edges: edges, width: gw, height: gh)
        let normals = surfaceNormals(z: z, edges: edges, width: gw, height: gh, focal: focal)

        // Strati nascosti: cosa c'è dietro i bordi degli oggetti, visibile muovendo la testa.
        // Ogni strato lavora sull'immagine e sulla profondità "composte" del precedente
        // (primo piano tolto nella zona riempita), e solo dentro la zona riempita prima.
        var timings = Timings()
        var layers: [Layer] = []
        var compositeColors = rgba
        var compositeDepth = z
        var allowed = [Bool](repeating: true, count: gw * gh)
        progress?(.layers)
        for _ in 0..<max(0, settings.maxLayers) {
            guard let layer = fillLayer(rgba: compositeColors, z: compositeDepth, allowed: allowed,
                                        width: gw, height: gh, focal: focal, maxTravel: settings.maxTravel,
                                        fill: fill, timings: &timings) else { break }
            layers.append(layer)
            for i in 0..<(gw * gh) where layer.mask[i] {
                compositeDepth[i] = layer.depth[i]
                compositeColors[i * 4] = layer.colors[i * 4]
                compositeColors[i * 4 + 1] = layer.colors[i * 4 + 1]
                compositeColors[i * 4 + 2] = layer.colors[i * 4 + 2]
            }
            allowed = layer.mask
        }
        fill?.finish()
        progress?(.splats)
        let splatStart = Date()

        // Tetto: gli splat nascosti non superano il 60% dei visibili né il tetto totale;
        // altrimenti passo 2×2, raggio doppio.
        let hiddenTotal = layers.reduce(0) { $0 + $1.count }
        let step = Float(hiddenTotal) > 0.6 * Float(gw * gh) || gw * gh + hiddenTotal > settings.maxSplats ? 2 : 1

        let s = settings.worldScale
        let shC0 = SplatPoint.Color.SH_C0
        let identity = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        let cx = Float(gw) / 2
        let cy = Float(gh) / 2
        let buffer = try MetalBuffer<EncodedSplatPoint>(device: device, capacity: gw * gh + hiddenTotal)
        var written = 0
        var skinCount = 0
        var floorCount = 0
        var tangentCount = 0
        let k = settings.discRadius
        let cosTangent = cos(tangentMinAngle * .pi / 180)
        for y in 0..<gh {
            for x in 0..<gw {
                let i = y * gw + x
                guard z[i] > 0 else { continue }   // strato lontano
                if skin[i] {
                    // Scartato: diventa un buco, coperto dagli strati nascosti e da "Crea mondo".
                    skinCount += 1
                    continue
                }
                let depthMeters = z[i]
                let pixel = depthMeters / focal
                // OpenCV: x destra, y giù, z avanti -> progetto: y su, avanti = -z
                let X = (Float(x) + 0.5 - cx) * pixel
                let Y = (Float(y) + 0.5 - cy) * pixel
                let meters = SIMD3<Float>(X, -Y, -depthMeters)
                let position = meters * s
                let radius = k * pixel * s
                let color = SIMD3<Float>(Float(rgba[i * 4]), Float(rgba[i * 4 + 1]), Float(rgba[i * 4 + 2])) / 255
                if floorMask[i], let floor {
                    // Pavimento: disco steso lungo il pavimento, allungato lungo il raggio (al massimo 4×).
                    let n = floor.normal
                    let ray = simd_normalize(meters)
                    var along = ray - simd_dot(ray, n) * n
                    let length = simd_length(along)
                    if length > 1e-4 {
                        along /= length
                        let side = simd_cross(n, along)
                        let stretch = min(1 / max(abs(simd_dot(ray, n)), 1e-3), 4)
                        let rotation = simd_quatf(simd_float3x3(columns: (along, side, n)))
                        buffer.values[written] = EncodedSplatPoint(position: position,
                                                                   colorSH0: (color - 0.5) / shC0,
                                                                   opacity: 0.98,
                                                                   scale: SIMD3(radius * stretch, radius, radius * 0.3),
                                                                   rotation: rotation)
                        written += 1
                        floorCount += 1
                        continue
                    }
                }
                // v16: superfici viste di sbieco (> 60° tra normale e raggio): disco sul piano tangente,
                // allungato di 1/cos(θ) lungo la pendenza (al massimo 4×): niente strisce a zebra.
                let n = normals[i]
                let ray = simd_normalize(meters)
                let cosAngle = abs(simd_dot(ray, n))
                if cosAngle < cosTangent {
                    var along = ray - simd_dot(ray, n) * n
                    let length = simd_length(along)
                    if length > 1e-4 {
                        along /= length
                        let side = simd_cross(n, along)
                        let stretch = min(1 / max(cosAngle, 1e-3), maxStretch)
                        let rotation = simd_quatf(simd_float3x3(columns: (along, side, n)))
                        buffer.values[written] = EncodedSplatPoint(position: position,
                                                                   colorSH0: (color - 0.5) / shC0,
                                                                   opacity: 0.98,
                                                                   scale: SIMD3(radius * stretch, radius, radius * 0.3),
                                                                   rotation: rotation)
                        written += 1
                        tangentCount += 1
                        continue
                    }
                }
                buffer.values[written] = EncodedSplatPoint(position: position,
                                                           colorSH0: (color - 0.5) / shC0,
                                                           opacity: 0.98,
                                                           scale: SIMD3(radius, radius, radius * 0.3),
                                                           rotation: identity)
                written += 1
            }
        }

        // Strati nascosti: un disco per pixel come sopra (o uno ogni 2×2 col raggio doppio).
        let magenta = SIMD3<Float>(1, 0, 1)
        for layer in layers {
            for y in stride(from: 0, to: gh, by: step) {
                for x in stride(from: 0, to: gw, by: step) {
                    let i = y * gw + x
                    guard layer.mask[i] else { continue }
                    let behind = layer.depth[i]
                    let bgPixel = behind / focal
                    let bgPosition = SIMD3<Float>((Float(x) + 0.5 - cx) * bgPixel,
                                                  -(Float(y) + 0.5 - cy) * bgPixel,
                                                  -behind) * s
                    let bgColor = settings.highlightFill ? magenta
                        : SIMD3<Float>(Float(layer.colors[i * 4]), Float(layer.colors[i * 4 + 1]),
                                       Float(layer.colors[i * 4 + 2])) / 255
                    let bgRadius = k * bgPixel * s * Float(step)
                    buffer.values[written] = EncodedSplatPoint(position: bgPosition,
                                                               colorSH0: (bgColor - 0.5) / shC0,
                                                               opacity: 0.98,
                                                               scale: SIMD3(bgRadius, bgRadius, bgRadius * 0.3),
                                                               rotation: identity)
                    written += 1
                }
            }
        }
        buffer.count = written
        timings.splats = Date().timeIntervalSince(splatStart)

        let perLayer = layers.map { layer -> Int in
            guard step > 1 else { return layer.count }
            var n = 0
            for y in stride(from: 0, to: gh, by: step) {
                for x in stride(from: 0, to: gw, by: step) where layer.mask[y * gw + x] { n += 1 }
            }
            return n
        }
        let fogColor = FogColor.from(rgba: rgba, count: gw * gh)
        let (near, farRange) = settings.scene.range
        var skyInverse = 1 / farRange + skyDisparity * (1 / near - 1 / farRange)
        if let metric { skyInverse = metric.a * (bounds.lo + skyDisparity * (bounds.hi - bounds.lo)) + metric.b }
        let basis = PhotoBasis(width: gw, height: gh, focal: focal, depth: z, floor: floor,
                               fogColor: fogColor, scene: settings.scene, rgba: rgba, skyInverse: skyInverse)
        let farPixels = far.reduce(0) { $0 + ($1 ? 1 : 0) }
        var farBuffer: MetalBuffer<EncodedSplatPoint>?
        var cells = 0
        if farPixels > 0 {
            let layer = farLayer(rgba: rgba, far: far, width: gw, height: gh, focal: focal,
                                 fogColor: fogColor, worldScale: s)
            cells = layer.cells
            let b = try MetalBuffer<EncodedSplatPoint>(device: device, capacity: max(1, layer.points.count))
            layer.points.withUnsafeBufferPointer { src in
                if let base = src.baseAddress { b.values.update(from: base, count: src.count) }
            }
            b.count = layer.points.count
            farBuffer = b
        }
        return Output(buffer: buffer,
                      layerSplats: perLayer,
                      lamaCrops: layers.reduce(0) { $0 + $1.crops },
                      inpainted: !layers.isEmpty && layers.allSatisfy(\.inpainted),
                      hiddenStep: step,
                      timings: timings,
                      basis: basis,
                      skinCount: skinCount,
                      floorCount: floorCount,
                      far: farBuffer,
                      farPixels: farPixels,
                      extensionCells: cells,
                      skyPixels: skyPixels,
                      tangentCount: tangentCount)
    }

    /// Uno strato del riempimento dietro i bordi ("3D Photography using Context-aware Layered
    /// Depth Inpainting", Shih et al. 2020, solo l'idea, reimplementata):
    /// 1. zona nascosta lungo ogni bordo di profondità, larga quanto si scopre spostandosi di `maxTravel`;
    /// 2. profondità dello sfondo interpolata dal contesto vicino;
    /// 3. colori da LaMa/Moebius a risoluzione piena (o colore allungato se mancano);
    /// 4. con la profondità "stimata": Depth Anything sull'immagine composta, allineato allo sfondo.
    /// `allowed`: dove può stare la zona (tutto per il primo strato, la zona precedente per gli altri).
    /// Stessa logica di tools/fill_behind_test.py e tools/fill_depth_align_test.py.
    static func fillLayer(rgba: [UInt8], z: [Float], allowed: [Bool], width w: Int, height h: Int,
                          focal: Float, maxTravel: Float, fill: FillModels?,
                          timings: inout Timings) -> Layer? {
        var start = Date()
        let ring = occludedRing(z: z, allowed: allowed, width: w, height: h, focal: focal, maxTravel: maxTravel)
        timings.rings += Date().timeIntervalSince(start)
        guard ring.count > 0 else { return nil }

        start = Date()
        var depth = backgroundDepth(z: z, mask: ring.mask, far: ring.far,
                                    sources: ring.sources, sourceFar: ring.sourceFar, width: w, height: h)
        timings.depth += Date().timeIntervalSince(start)

        start = Date()
        var colors: [UInt8]
        var crops = 0
        var inpainted = false
        if let fill, let result = try? fill.inpaint(rgba: rgba, width: w, height: h, mask: ring.mask, seed: ring.seed) {
            colors = result.colors
            crops = result.crops
            inpainted = true
        } else {
            // Senza LaMa: colore del pixel di sfondo da cui parte la zona.
            colors = rgba
            for i in 0..<(w * h) where ring.mask[i] {
                let j = Int(ring.seed[i]) * 4
                colors[i * 4] = rgba[j]
                colors[i * 4 + 1] = rgba[j + 1]
                colors[i * 4 + 2] = rgba[j + 2]
            }
        }
        timings.lama += Date().timeIntervalSince(start)

        if let fill, fill.settings.depthMode == .estimated {
            start = Date()
            if let estimate = fill.estimateDisparity(rgba: colors, width: w, height: h) {
                let aligned = alignedFillDepth(z: z, mask: ring.mask, far: ring.far, smooth: depth,
                                               estimate: estimate, width: w, height: h)
                depth = aligned.depth
                fill.countZones(estimated: aligned.estimated, total: aligned.zones)
            }
            timings.estimate += Date().timeIntervalSince(start)
        }
        return Layer(mask: ring.mask, depth: depth, colors: colors, count: ring.count,
                     crops: crops, inpainted: inpainted)
    }

    /// Raggio della zona nascosta dietro un bordo: quanto si scopre spostando la testa di
    /// `maxTravel` (più un 20%), tra 8 pixel e il 35% del lato lungo.
    static func ringRadius(near zn: Float, far zf: Float, focal: Float, maxTravel: Float, longSide: Int) -> Int {
        let r = (1.2 * focal * maxTravel * (1 / zn - 1 / zf)).rounded()
        return Int(min(max(r, 8), Float(Int(0.35 * Float(longSide)))))
    }

    /// Pixel in primo piano vicini a un salto di profondità: dietro di loro va ricostruito lo sfondo.
    /// BFS in ordine di distanza: un pixel va al bordo più vicino, ma ogni seme avanza solo entro
    /// il proprio raggio (`ringRadius`); dove si ferma, proseguono i semi con raggio maggiore.
    /// Per ogni pixel: profondità del lato lontano (`far`) e pixel di sfondo di partenza (`seed`).
    /// `sources`/`sourceFar`: pixel di sfondo accanto ai semi e loro profondità.
    private static func occludedRing(z: [Float], allowed: [Bool], width w: Int, height h: Int,
                                     focal: Float, maxTravel: Float)
        -> (mask: [Bool], far: [Float], seed: [Int32], sources: [Int], sourceFar: [Float], count: Int) {
        var far = [Float](repeating: 0, count: w * h)
        var seed = [Int32](repeating: 0, count: w * h)
        var remaining = [Int32](repeating: -1, count: w * h)
        var queue: [Int] = []
        var sources: [Int] = []
        var sourceFar: [Float] = []
        queue.reserveCapacity(w * h / 8)
        let longSide = max(w, h)

        for y in 1..<(h - 1) {
            for x in 1..<(w - 1) {
                let p = y * w + x
                let zp = z[p]
                guard zp > 0, allowed[p] else { continue }
                var farthest: Float = 0
                var farIndex = -1
                for q in [p - 1, p + 1, p - w, p + w] where z[q] > zp * 1.08 && z[q] > farthest {
                    farthest = z[q]
                    farIndex = q
                }
                guard farIndex >= 0 else { continue }
                far[p] = farthest
                seed[p] = Int32(farIndex)
                remaining[p] = Int32(ringRadius(near: zp, far: farthest, focal: focal,
                                                maxTravel: maxTravel, longSide: longSide))
                queue.append(p)
                sources.append(farIndex)
                sourceFar.append(farthest)
            }
        }

        var head = 0
        while head < queue.count {
            let p = queue[head]
            head += 1
            let r = remaining[p]
            guard r > 0 else { continue }
            let x = p % w
            let y = p / w
            for (q, ok) in [(p - 1, x > 0), (p + 1, x < w - 1), (p - w, y > 0), (p + w, y < h - 1)] where ok {
                guard allowed[q], remaining[q] < 0, z[q] > 0, z[q] * 1.08 < far[p] else { continue }
                remaining[q] = r - 1
                far[q] = far[p]
                seed[q] = seed[p]
                queue.append(q)
            }
        }
        let mask = remaining.map { $0 >= 0 }
        return (mask, far, seed, sources, sourceFar, queue.count)
    }

    /// Gruppo di profondità (fasce larghe il 25%): ogni gruppo si interpola a parte,
    /// così lo sfondo di una sedia non si mescola con la parete dietro.
    private static func depthGroup(_ z: Float) -> Int {
        Int((log(max(z, 1e-6)) / log(1.25)).rounded(.down))
    }

    /// Profondità dello sfondo nella zona nascosta: disparità (1/z) interpolata a piramide
    /// (push-pull) partendo solo dai pixel di sfondo vicini ai bordi del proprio gruppo, collegati
    /// senza attraversare altri salti e non più vicini di 0,9 × la profondità del lato lontano.
    /// Vincolo: sfondo ≥ 1,08 × primo piano.
    private static func backgroundDepth(z: [Float], mask: [Bool], far: [Float], sources: [Int], sourceFar: [Float],
                                        width w: Int, height h: Int) -> [Float] {
        var out = [Float](repeating: 0, count: w * h)
        let reach = max(8, Int(0.02 * Float(max(w, h))))
        var members: [Int: [Int]] = [:]
        for i in 0..<(w * h) where mask[i] { members[depthGroup(far[i]), default: []].append(i) }
        var groupSources: [Int: [Int]] = [:]
        for k in sources.indices { groupSources[depthGroup(sourceFar[k]), default: []].append(sources[k]) }

        for (group, pixels) in members {
            var groupMask = [Bool](repeating: false, count: w * h)
            var zMin = Float.greatestFiniteMagnitude
            for i in pixels {
                groupMask[i] = true
                zMin = min(zMin, far[i])
            }
            let limit = 0.9 * zMin

            // Contesto: BFS dai pixel di sfondo accanto ai semi, senza attraversare salti (8%).
            var distance = [Int32](repeating: -1, count: w * h)
            var queue: [Int] = []
            for q in groupSources[group] ?? [] where distance[q] < 0 && !groupMask[q] && z[q] >= limit {
                distance[q] = 0
                queue.append(q)
            }
            var head = 0
            while head < queue.count {
                let p = queue[head]
                head += 1
                guard distance[p] < Int32(reach) else { continue }
                let x = p % w
                let y = p / w
                for (q, ok) in [(p - 1, x > 0), (p + 1, x < w - 1), (p - w, y > 0), (p + w, y < h - 1)] where ok {
                    guard distance[q] < 0, !groupMask[q], z[q] >= limit,
                          max(z[q], z[p]) < 1.08 * min(z[q], z[p]) else { continue }
                    distance[q] = distance[p] + 1
                    queue.append(q)
                }
            }

            var value = [Float](repeating: 0, count: w * h)
            var weight = [Float](repeating: 0, count: w * h)
            var anyKnown = false
            for i in 0..<(w * h) {
                let known = queue.isEmpty ? (!mask[i] && z[i] >= limit && z[i] > 0) : distance[i] >= 0
                guard known else { continue }
                value[i] = 1 / max(z[i], 1e-6)
                weight[i] = 1
                anyKnown = true
            }
            let disparity = anyKnown ? pushPull(value, weight, width: w, height: h) : value
            for i in pixels {
                let behind = anyKnown ? 1 / max(disparity[i], 1e-6) : far[i]
                out[i] = max(behind, 1.08 * z[i])
            }
        }
        return out
    }

    /// Interpolazione a piramide: dove weight < 1 il valore viene dal livello più grosso
    /// (media pesata dei pixel noti), ingrandito in modo bilineare.
    static func pushPull(_ value: [Float], _ weight: [Float], width w: Int, height h: Int) -> [Float] {
        if w <= 1 || h <= 1 {
            var sv: Float = 0
            var sw: Float = 0
            for i in value.indices {
                sv += value[i] * weight[i]
                sw += weight[i]
            }
            return [Float](repeating: sw > 0 ? sv / sw : 0, count: value.count)
        }
        let w2 = (w + 1) / 2
        let h2 = (h + 1) / 2
        var coarseValue = [Float](repeating: 0, count: w2 * h2)
        var coarseWeight = [Float](repeating: 0, count: w2 * h2)
        for y in 0..<h {
            for x in 0..<w {
                let i = y * w + x
                let c = (y / 2) * w2 + x / 2
                coarseValue[c] += value[i] * weight[i]
                coarseWeight[c] += weight[i]
            }
        }
        for c in 0..<(w2 * h2) {
            coarseValue[c] = coarseWeight[c] > 0 ? coarseValue[c] / coarseWeight[c] : 0
            coarseWeight[c] = min(coarseWeight[c], 1)
        }
        let coarse = pushPull(coarseValue, coarseWeight, width: w2, height: h2)

        var out = value
        for y in 0..<h {
            let fy = min(max((Float(y) + 0.5) / 2 - 0.5, 0), Float(h2 - 1))
            let y0 = Int(fy), y1 = min(y0 + 1, h2 - 1), ty = fy - Float(y0)
            for x in 0..<w {
                let i = y * w + x
                let wt = weight[i]
                guard wt < 1 else { continue }
                let fx = min(max((Float(x) + 0.5) / 2 - 0.5, 0), Float(w2 - 1))
                let x0 = Int(fx), x1 = min(x0 + 1, w2 - 1), tx = fx - Float(x0)
                let up = (coarse[y0 * w2 + x0] * (1 - tx) + coarse[y0 * w2 + x1] * tx) * (1 - ty)
                    + (coarse[y1 * w2 + x0] * (1 - tx) + coarse[y1 * w2 + x1] * tx) * ty
                out[i] = wt * value[i] + (1 - wt) * up
            }
        }
        return out
    }

    /// Colori sRGB (RGBA, 8 bit) della foto ridimensionata alla griglia.
    private static func colors(_ image: CGImage, width: Int, height: Int) throws -> [UInt8] {
        var data = [UInt8](repeating: 0, count: width * height * 4)
        let ok = data.withUnsafeMutableBytes { raw -> Bool in
            guard let context = CGContext(data: raw.baseAddress, width: width, height: height,
                                          bitsPerComponent: 8, bytesPerRow: width * 4,
                                          space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            context.interpolationQuality = .high
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard ok else { throw DepthSplatError.cannotDraw }
        return data
    }

    /// Disparità relativa -> metri sulla griglia. `guided`: disparità già ingrandita sulla griglia
    /// (guidedDisparity); gli estremi robusti si calcolano sulla mappa originale.
    /// Estremi robusti (2° e 98° percentile) della disparità, per ignorare pochi pixel anomali.
    static func disparityBounds(_ depth: DepthMap) -> (lo: Float, hi: Float) {
        let step = max(1, depth.values.count / 100_000)
        var sample: [Float] = []
        var k = 0
        while k < depth.values.count {
            if depth.values[k].isFinite { sample.append(depth.values[k]) }
            k += step
        }
        sample.sort()
        var lo: Float = sample.isEmpty ? 0 : sample[Int(Float(sample.count - 1) * 0.02)]
        var hi: Float = sample.isEmpty ? 1 : sample[Int(Float(sample.count - 1) * 0.98)]
        if !(hi - lo > 1e-6) { lo = 0; hi = max(lo + 1, hi) }
        return (lo, hi)
    }

    private static func metricDepth(_ depth: DepthMap, guided: [Float], width: Int, height: Int, scene: Scene,
                                    metric: StereoDepth.Fit?) -> [Float] {
        let (lo, hi) = disparityBounds(depth)

        let (near, far) = scene.range
        let invNear = 1 / near
        let invFar = 1 / far
        var z = [Float](repeating: far, count: width * height)
        for y in 0..<height {
            for x in 0..<width {
                var disparity = guided[y * width + x]
                if !disparity.isFinite { disparity = lo }
                if let metric {
                    // Metri veri dalla coppia stereo (oltre 80 m: sfondo lontano).
                    let inverse = metric.a * disparity + metric.b
                    z[y * width + x] = inverse > 1.0 / 80 ? max(0.15, 1 / inverse) : 80
                } else {
                    let t = min(max((disparity - lo) / (hi - lo), 0), 1)
                    z[y * width + x] = 1 / (invFar + t * (invNear - invFar))
                }
            }
        }
        return z
    }

    /// Profondità "stimata" della zona riempita (tools/fill_depth_align_test.py):
    /// per ogni zona (componente 4-connessa della maschera) scala e offset in disparità tra la stima di
    /// Depth Anything sull'immagine composta e lo sfondo noto attorno alla zona (entro il 2% del lato,
    /// non più vicino di 0,9 × il lato lontano), minimi quadrati con scarto dei punti anomali.
    /// Se lo sfondo attorno ha poca escursione (p90−p10 < 25% della mediana) la scala è quella globale
    /// (tutta l'immagine fuori dalla maschera) e si stima solo l'offset. Con pochi punti (< 40) o
    /// residuo mediano > 8% la zona resta liscia (push-pull). Vincolo ≥ 1,08 × primo piano; sul bordo
    /// della zona si parte dal push-pull e si passa alla stima in 5 pixel.
    static func alignedFillDepth(z: [Float], mask: [Bool], far: [Float], smooth: [Float], estimate: [Float],
                                 width w: Int, height h: Int) -> (depth: [Float], estimated: Int, zones: Int) {
        let blend = 5
        let minPoints = 40
        let maxResidual: Float = 0.08
        let spread: Float = 0.25
        let n = w * h

        // Zone: componenti 4-connesse.
        var label = [Int32](repeating: -1, count: n)
        var zones = 0
        var stack: [Int] = []
        for start in 0..<n where mask[start] && label[start] < 0 {
            label[start] = Int32(zones)
            stack.append(start)
            while let p = stack.popLast() {
                let x = p % w, y = p / w
                for (q, ok) in [(p - 1, x > 0), (p + 1, x < w - 1), (p - w, y > 0), (p + w, y < h - 1)] where ok {
                    if mask[q] && label[q] < 0 { label[q] = Int32(zones); stack.append(q) }
                }
            }
            zones += 1
        }
        guard zones > 0 else { return (smooth, 0, 0) }

        // Distanza dentro la zona dal pixel fuori più vicino (1 = sul bordo), fino a blend + 2.
        var inside = [Int32](repeating: 0, count: n)
        var queue: [Int] = []
        for p in 0..<n where mask[p] {
            let x = p % w, y = p / w
            let border = (x > 0 && !mask[p - 1]) || (x < w - 1 && !mask[p + 1])
                || (y > 0 && !mask[p - w]) || (y < h - 1 && !mask[p + w])
            if border { inside[p] = 1; queue.append(p) }
        }
        var head = 0
        while head < queue.count {
            let p = queue[head]
            head += 1
            guard inside[p] < Int32(blend + 2) else { continue }
            let x = p % w, y = p / w
            for (q, ok) in [(p - 1, x > 0), (p + 1, x < w - 1), (p - w, y > 0), (p + w, y < h - 1)] where ok {
                if mask[q] && inside[q] == 0 { inside[q] = inside[p] + 1; queue.append(q) }
            }
        }

        // Fascia di sfondo attorno a ogni zona: BFS verso l'esterno, ogni pixel alla zona più vicina.
        let reach = max(8, Int(0.02 * Float(max(w, h))))
        var bandZone = [Int32](repeating: -1, count: n)
        var bandDistance = [Int32](repeating: 0, count: n)
        queue.removeAll(keepingCapacity: true)
        for p in 0..<n where mask[p] && inside[p] == 1 { queue.append(p) }
        head = 0
        while head < queue.count {
            let p = queue[head]
            head += 1
            let zone = mask[p] ? label[p] : bandZone[p]
            guard bandDistance[p] < Int32(reach) else { continue }
            let x = p % w, y = p / w
            for (q, ok) in [(p - 1, x > 0), (p + 1, x < w - 1), (p - w, y > 0), (p + w, y < h - 1)] where ok {
                guard !mask[q], bandZone[q] < 0 else { continue }
                bandZone[q] = zone
                bandDistance[q] = bandDistance[p] + 1
                queue.append(q)
            }
        }

        // Scala globale: tutta l'immagine fuori dalla maschera (al massimo ~200 mila punti).
        let every = max(1, n / 200_000)
        var gx: [Float] = []
        var gy: [Float] = []
        var k = 0
        while k < n {
            if !mask[k], z[k] > 0, estimate[k].isFinite { gx.append(estimate[k]); gy.append(1 / z[k]) }
            k += every
        }
        let global = robustAffine(x: gx, y: gy, fixedScale: nil)

        var zoneMin = [Float](repeating: .greatestFiniteMagnitude, count: zones)
        for p in 0..<n where mask[p] { zoneMin[Int(label[p])] = min(zoneMin[Int(label[p])], far[p]) }
        var xs = [[Float]](repeating: [], count: zones)
        var ys = [[Float]](repeating: [], count: zones)
        for p in 0..<n where bandZone[p] >= 0 {
            let zone = Int(bandZone[p])
            guard z[p] > 0, z[p] >= 0.9 * zoneMin[zone], estimate[p].isFinite else { continue }
            xs[zone].append(estimate[p])
            ys[zone].append(1 / z[p])
        }

        var fit = [(s: Float, o: Float)?](repeating: nil, count: zones)
        for zone in 0..<zones where xs[zone].count >= minPoints {
            let sorted = ys[zone].sorted()
            let p10 = sorted[sorted.count / 10], p90 = sorted[sorted.count * 9 / 10]
            let narrow = (p90 - p10) < spread * sorted[sorted.count / 2]
            let fixed: Float? = narrow && global.s > 0 ? global.s : nil
            let r = robustAffine(x: xs[zone], y: ys[zone], fixedScale: fixed)
            if r.used >= minPoints && r.residual <= maxResidual && r.s > 0 { fit[zone] = (r.s, r.o) }
        }

        var out = smooth
        for p in 0..<n where mask[p] {
            guard let f = fit[Int(label[p])], estimate[p].isFinite else { continue }
            let disparity = f.s * estimate[p] + f.o
            guard disparity > 1e-6 else { continue }
            let est = max(1 / disparity, 1.08 * z[p])
            let t = min(max(Float(inside[p] - 1) / Float(blend), 0), 1)
            // Sfumatura in disparità: dal push-pull sul bordo alla stima all'interno.
            out[p] = max(1 / ((1 - t) / max(smooth[p], 1e-6) + t / est), 1.08 * z[p])
        }
        return (out, fit.compactMap { $0 }.count, zones)
    }

    /// y ≈ s·x + o: minimi quadrati con scarto dei punti anomali (3 giri, residuo < 2,5 × 1,4826 × MAD).
    /// Con `fixedScale` si stima solo l'offset. `residual`: residuo relativo mediano dei punti tenuti.
    static func robustAffine(x: [Float], y: [Float], fixedScale: Float?) -> (s: Float, o: Float, used: Int, residual: Float) {
        guard x.count >= 2 else { return (0, 0, 0, 1) }
        var keep = [Bool](repeating: true, count: x.count)
        var s: Double = 1
        var o: Double = 0
        for _ in 0..<3 {
            var count = 0.0, mx = 0.0, my = 0.0
            for i in x.indices where keep[i] { count += 1; mx += Double(x[i]); my += Double(y[i]) }
            guard count >= 2 else { break }
            mx /= count
            my /= count
            if let fixedScale {
                s = Double(fixedScale)
            } else {
                var sxy = 0.0, sxx = 0.0
                for i in x.indices where keep[i] {
                    let dx = Double(x[i]) - mx
                    sxx += dx * dx
                    sxy += dx * (Double(y[i]) - my)
                }
                s = sxx > 1e-12 ? sxy / sxx : 0
            }
            o = my - s * mx
            var residuals: [Double] = []
            residuals.reserveCapacity(x.count)
            for i in x.indices where keep[i] { residuals.append(abs(s * Double(x[i]) + o - Double(y[i]))) }
            residuals.sort()
            let mad = residuals[residuals.count / 2] + 1e-9
            for i in x.indices { keep[i] = abs(s * Double(x[i]) + o - Double(y[i])) < 2.5 * 1.4826 * mad + 1e-6 }
        }
        var relative: [Float] = []
        for i in x.indices where keep[i] {
            relative.append(Float(abs(s * Double(x[i]) + o - Double(y[i])) / max(abs(Double(y[i])), 1e-6)))
        }
        relative.sort()
        return (Float(s), Float(o), relative.count, relative.isEmpty ? 1 : relative[relative.count / 2])
    }

    /// Mappa di Depth Anything campionata (bilineare) sulla griglia, valori grezzi (NaN se non validi).
    static func sample(_ depth: DepthMap, width: Int, height: Int) -> [Float] {
        var out = [Float](repeating: .nan, count: width * height)
        let sx = Float(depth.width) / Float(width)
        let sy = Float(depth.height) / Float(height)
        for y in 0..<height {
            let fy = min(max((Float(y) + 0.5) * sy - 0.5, 0), Float(depth.height - 1))
            let y0 = Int(fy), y1 = min(y0 + 1, depth.height - 1), ty = fy - Float(y0)
            for x in 0..<width {
                let fx = min(max((Float(x) + 0.5) * sx - 0.5, 0), Float(depth.width - 1))
                let x0 = Int(fx), x1 = min(x0 + 1, depth.width - 1), tx = fx - Float(x0)
                let a = depth.values[y0 * depth.width + x0], b = depth.values[y0 * depth.width + x1]
                let c = depth.values[y1 * depth.width + x0], d = depth.values[y1 * depth.width + x1]
                out[y * width + x] = (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty
            }
        }
        return out
    }

    /// Dove la profondità salta di più del 10% nel vicinato (2r+1)×(2r+1), il pixel va sul lato
    /// più vicino (minimo o massimo del vicinato): i pixel "volanti" a metà tra primo piano e sfondo
    /// spariscono. I valori ≤ 0 (profondità non valida) vengono ignorati. Minimo e massimo separabili.
    static func snapEdges(_ z: inout [Float], width w: Int, height h: Int, radius r: Int = 1, near: [Bool]? = nil) {
        guard w > 2 * r, h > 2 * r else { return }
        let n = w * h
        var rowMin = [Float](repeating: .greatestFiniteMagnitude, count: n)
        var rowMax = [Float](repeating: 0, count: n)
        for y in 0..<h {
            for x in 0..<w {
                var lo = Float.greatestFiniteMagnitude
                var hi: Float = 0
                for xx in max(0, x - r)...min(w - 1, x + r) {
                    let v = z[y * w + xx]
                    guard v > 0 else { continue }
                    lo = min(lo, v)
                    hi = max(hi, v)
                }
                rowMin[y * w + x] = lo
                rowMax[y * w + x] = hi
            }
        }
        let source = z
        for y in 0..<h {
            for x in 0..<w {
                let v = source[y * w + x]
                guard v > 0 else { continue }
                if let near, !near[y * w + x] { continue }
                var zMin = Float.greatestFiniteMagnitude
                var zMax: Float = 0
                for yy in max(0, y - r)...min(h - 1, y + r) {
                    zMin = min(zMin, rowMin[yy * w + x])
                    zMax = max(zMax, rowMax[yy * w + x])
                }
                guard zMax > 0, zMax - zMin > 0.1 * zMin else { continue }
                z[y * w + x] = (v - zMin) < (zMax - v) ? zMin : zMax
            }
        }
    }

    /// Ingrandimento della disparità di Depth Anything guidato dal colore (joint bilateral upsampling):
    /// per ogni pixel della griglia, media dei 3×3 campioni a bassa risoluzione attorno, pesata per
    /// distanza (sigma 0,8 pixel bassi) e somiglianza di colore con il campione (sigma 0,08).
    /// Così il salto di profondità cade sul bordo vero dell'immagine e non viene sfumato.
    static func guidedDisparity(_ depth: DepthMap, rgba: [UInt8], width w: Int, height h: Int) -> [Float] {
        let lw = depth.width, lh = depth.height
        // Colori medi della foto su ogni pixel della mappa di profondità.
        var low = [Float](repeating: 0, count: lw * lh * 3)
        for j in 0..<lh {
            let y0 = j * h / lh, y1 = max(y0 + 1, (j + 1) * h / lh)
            for i in 0..<lw {
                let x0 = i * w / lw, x1 = max(x0 + 1, (i + 1) * w / lw)
                var r: Float = 0, g: Float = 0, b: Float = 0
                for y in y0..<min(y1, h) {
                    for x in x0..<min(x1, w) {
                        let k = (y * w + x) * 4
                        r += Float(rgba[k]); g += Float(rgba[k + 1]); b += Float(rgba[k + 2])
                    }
                }
                let count = Float((min(y1, h) - y0) * (min(x1, w) - x0)) * 255
                low[(j * lw + i) * 3] = r / count
                low[(j * lw + i) * 3 + 1] = g / count
                low[(j * lw + i) * 3 + 2] = b / count
            }
        }
        let spatial: Float = 1 / (2 * 0.8 * 0.8)
        let range: Float = 1 / (2 * 0.08 * 0.08)
        let sx = Float(lw) / Float(w)
        let sy = Float(lh) / Float(h)
        var out = [Float](repeating: .nan, count: w * h)
        for y in 0..<h {
            let fy = min(max((Float(y) + 0.5) * sy - 0.5, 0), Float(lh - 1))
            let cy = Int(fy.rounded())
            for x in 0..<w {
                let fx = min(max((Float(x) + 0.5) * sx - 0.5, 0), Float(lw - 1))
                let cx = Int(fx.rounded())
                let k = (y * w + x) * 4
                let r = Float(rgba[k]) / 255, g = Float(rgba[k + 1]) / 255, b = Float(rgba[k + 2]) / 255
                var num: Float = 0
                var den: Float = 0
                for yy in max(0, cy - 1)...min(lh - 1, cy + 1) {
                    for xx in max(0, cx - 1)...min(lw - 1, cx + 1) {
                        let v = depth.values[yy * lw + xx]
                        guard v.isFinite else { continue }
                        let dy = fy - Float(yy), dx = fx - Float(xx)
                        let c = (yy * lw + xx) * 3
                        let dr = r - low[c], dg = g - low[c + 1], db = b - low[c + 2]
                        let weight = exp(-(dx * dx + dy * dy) * spatial - (dr * dr + dg * dg + db * db) * range) + 1e-12
                        num += weight * v
                        den += weight
                    }
                }
                if den > 0 { out[y * w + x] = num / den }
            }
        }
        return out
    }

    // MARK: - v16: salti, normali, strato lontano (tools/landscape_test.py, stessi nomi)

    /// Salti tra pixel vicini: `x[i]` tra i e i+1, `y[i]` tra i e i+w.
    struct Edges {
        var x: [Bool]
        var y: [Bool]
    }

    /// Salto = passo di disparità relativo > `skinJump` (6%) e > `jumpRatio` (3) × il più piccolo dei
    /// passi a due pixel di distanza. Su un piano la disparità è lineare nell'immagine: i passi restano
    /// uguali e una pendenza continua, anche vista di sbieco, non è un salto. Pixel non validi (z ≤ 0):
    /// nessun salto.
    static func depthEdges(_ z: [Float], width w: Int, height h: Int) -> Edges {
        let n = w * h
        var d = [Float](repeating: 0, count: n)
        for i in 0..<n where z[i] > 0 { d[i] = 1 / z[i] }
        var sx = [Float](repeating: 0, count: n)
        var sy = [Float](repeating: 0, count: n)
        for y in 0..<h {
            for x in 0..<(w - 1) {
                let i = y * w + x
                if d[i] > 0 && d[i + 1] > 0 { sx[i] = abs(d[i + 1] - d[i]) }
            }
        }
        for y in 0..<(h - 1) {
            for x in 0..<w {
                let i = y * w + x
                if d[i] > 0 && d[i + w] > 0 { sy[i] = abs(d[i + w] - d[i]) }
            }
        }
        var ex = [Bool](repeating: false, count: n)
        var ey = [Bool](repeating: false, count: n)
        for y in 0..<h {
            for x in 0..<(w - 1) {
                let i = y * w + x
                let step = sx[i]
                guard step > 0, step / max(d[i], d[i + 1]) > skinJump else { continue }
                let before = x >= 2 ? sx[i - 2] : 0
                let after = x + 2 < w - 1 ? sx[i + 2] : 0
                ex[i] = step > jumpRatio * min(before, after)
            }
        }
        for y in 0..<(h - 1) {
            for x in 0..<w {
                let i = y * w + x
                let step = sy[i]
                guard step > 0, step / max(d[i], d[i + w]) > skinJump else { continue }
                let before = y >= 2 ? sy[i - 2 * w] : 0
                let after = y + 2 < h - 1 ? sy[i + 2 * w] : 0
                ey[i] = step > jumpRatio * min(before, after)
            }
        }
        return Edges(x: ex, y: ey)
    }

    /// Pixel accanto a un salto, allargati di `radius` (finestra quadrata): dove agisce snapEdges.
    static func edgePixels(_ edges: Edges, width w: Int, height h: Int, radius: Int = 2) -> [Bool] {
        let n = w * h
        var mark = [Bool](repeating: false, count: n)
        for i in 0..<n {
            if edges.x[i] { mark[i] = true; if i + 1 < n { mark[i + 1] = true } }
            if edges.y[i] { mark[i] = true; if i + w < n { mark[i + w] = true } }
        }
        var rows = [Bool](repeating: false, count: n)
        for y in 0..<h {
            for x in 0..<w where mark[y * w + x] {
                for xx in max(0, x - radius)...min(w - 1, x + radius) { rows[y * w + xx] = true }
            }
        }
        var out = [Bool](repeating: false, count: n)
        for y in 0..<h {
            for x in 0..<w where rows[y * w + x] {
                for yy in max(0, y - radius)...min(h - 1, y + radius) { out[yy * w + x] = true }
            }
        }
        return out
    }

    /// Splat "a pelle" (v16): solo sui salti, cioè pixel con un salto su entrambi i lati (orizzontale
    /// o verticale), i pixel "volanti" tra primo piano e sfondo. Le pendenze continue restano.
    static func skinMask(edges: Edges, width w: Int, height h: Int) -> [Bool] {
        var skin = [Bool](repeating: false, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                let i = y * w + x
                if x > 0 && x < w - 1 && edges.x[i - 1] && edges.x[i] { skin[i] = true }
                if y > 0 && y < h - 1 && edges.y[i - w] && edges.y[i] { skin[i] = true }
            }
        }
        return skin
    }

    /// Media separabile (2r+1) della disparità senza attraversare salti: su un piano resta esatta.
    static func smoothDisparity(z: [Float], edges: Edges, width w: Int, height h: Int, radius r: Int) -> [Float] {
        let n = w * h
        var d = [Float](repeating: 0, count: n)
        for i in 0..<n where z[i] > 0 { d[i] = 1 / z[i] }
        // Orizzontale.
        var next = d
        var cum = [Int32](repeating: 0, count: max(w, h))
        for y in 0..<h {
            cum[0] = 0
            for x in 1..<w { cum[x] = cum[x - 1] + (edges.x[y * w + x - 1] ? 1 : 0) }
            for x in 0..<w {
                var sum: Float = 0
                var count: Float = 0
                for xx in max(0, x - r)...min(w - 1, x + r) where cum[xx] == cum[x] && z[y * w + xx] > 0 {
                    sum += d[y * w + xx]
                    count += 1
                }
                if count > 0 { next[y * w + x] = sum / count }
            }
        }
        d = next
        // Verticale.
        for x in 0..<w {
            cum[0] = 0
            for y in 1..<h { cum[y] = cum[y - 1] + (edges.y[(y - 1) * w + x] ? 1 : 0) }
            for y in 0..<h {
                var sum: Float = 0
                var count: Float = 0
                for yy in max(0, y - r)...min(h - 1, y + r) where cum[yy] == cum[y] && z[yy * w + x] > 0 {
                    sum += d[yy * w + x]
                    count += 1
                }
                if count > 0 { next[y * w + x] = sum / count }
            }
        }
        return next
    }

    /// Normali delle superfici (coordinate del progetto) dalla disparità lisciata: tangenti dai vicini
    /// senza salto (centrali se ci sono entrambi). Senza vicini: −raggio (disco rivolto alla camera).
    static func surfaceNormals(z: [Float], edges: Edges, width w: Int, height h: Int, focal: Float) -> [SIMD3<Float>] {
        let ds = smoothDisparity(z: z, edges: edges, width: w, height: h, radius: normalRadius)
        @inline(__always) func point(_ x: Int, _ y: Int) -> SIMD3<Float> {
            let v = ds[y * w + x]
            return FloorPlane.point(x: x, y: y, z: v > 0 ? 1 / v : 0, width: w, height: h, focal: focal)
        }
        var normals = [SIMD3<Float>](repeating: SIMD3(0, 0, 1), count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                let i = y * w + x
                guard z[i] > 0 else { continue }
                let p = point(x, y)
                let fx = x < w - 1 && !edges.x[i] && z[i + 1] > 0
                let bx = x > 0 && !edges.x[i - 1] && z[i - 1] > 0
                let fy = y < h - 1 && !edges.y[i] && z[i + w] > 0
                let by = y > 0 && !edges.y[i - w] && z[i - w] > 0
                var tx = SIMD3<Float>.zero, ty = SIMD3<Float>.zero
                if fx && bx { tx = 0.5 * (point(x + 1, y) - point(x - 1, y)) }
                else if fx { tx = point(x + 1, y) - p }
                else if bx { tx = p - point(x - 1, y) }
                if fy && by { ty = 0.5 * (point(x, y + 1) - point(x, y - 1)) }
                else if fy { ty = point(x, y + 1) - p }
                else if by { ty = p - point(x, y - 1) }
                let n = simd_cross(tx, ty)
                let length = simd_length(n)
                if (fx || bx) && (fy || by) && length > 1e-12 {
                    normals[i] = n / length
                } else {
                    let ray = FloorPlane.point(x: x, y: y, z: z[i], width: w, height: h, focal: focal)
                    normals[i] = -simd_normalize(ray)
                }
            }
        }
        return normals
    }

    /// Cielo: disparità normalizzata (0–1) < `skyDisparity`, collegata (4 vicini) al bordo alto.
    static func skyMask(_ t: [Float], width w: Int, height h: Int) -> [Bool] {
        var sky = [Bool](repeating: false, count: w * h)
        var stack: [Int] = []
        for x in 0..<w where t[x] < skyDisparity { sky[x] = true; stack.append(x) }
        while let p = stack.popLast() {
            let x = p % w, y = p / w
            for (q, ok) in [(p - 1, x > 0), (p + 1, x < w - 1), (p - w, y > 0), (p + w, y < h - 1)] where ok {
                if !sky[q] && t[q] < skyDisparity { sky[q] = true; stack.append(q) }
            }
        }
        return sky
    }

    /// Direzione (coordinate del progetto) per yaw (positivo = a sinistra) e pitch in radianti.
    @inline(__always) static func direction(yaw: Float, pitch: Float) -> SIMD3<Float> {
        SIMD3(-sin(yaw) * cos(pitch), sin(pitch), -cos(yaw) * cos(pitch))
    }

    /// Strato lontano: i pixel lontani della foto (cielo, montagne) su un piano a `farDepth` (300 m)
    /// lungo il loro raggio, più l'estensione oltre i bordi: celle di `extStep` (1°) su yaw ±(FOV/2 + 40°)
    /// e pitch dal fondo della foto allo zenit, a `extRadius` (450 m, dietro i pixel). Colore delle celle =
    /// push-pull dei colori lontani della foto; sotto l'orizzonte, dove non ci sono pixel lontani, sfumatura
    /// verso la nebbia fino a −`extFogDegrees`. Le celle tutte dentro la foto e tutte lontane si saltano.
    /// Il renderer lo disegna con la sola rotazione della testa: niente parallasse, mai nero.
    static func farLayer(rgba: [UInt8], far: [Bool], width w: Int, height h: Int, focal f: Float,
                         fogColor: SIMD3<Float>, worldScale s: Float,
                         discRadius k: Float = 0.6, withExtension: Bool = true) -> (points: [EncodedSplatPoint], cells: Int) {
        let shC0 = SplatPoint.Color.SH_C0
        let identity = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        var points: [EncodedSplatPoint] = []
        let cx = Float(w) / 2, cy = Float(h) / 2
        let r = k * farDepth / f * s
        for y in 0..<h {
            for x in 0..<w where far[y * w + x] {
                let i = y * w + x
                let position = SIMD3<Float>((Float(x) + 0.5 - cx) / f * farDepth,
                                            -(Float(y) + 0.5 - cy) / f * farDepth, -farDepth) * s
                let color = SIMD3<Float>(Float(rgba[i * 4]), Float(rgba[i * 4 + 1]), Float(rgba[i * 4 + 2])) / 255
                points.append(EncodedSplatPoint(position: position, colorSH0: (color - 0.5) / shC0, opacity: 0.98,
                                                scale: SIMD3(r, r, r * 0.3), rotation: identity))
            }
        }

        // v17: senza estensione (Genera mondo: il panorama copre il resto).
        if !withExtension { return (points, 0) }
        // Celle dell'estensione.
        let step = extStep * .pi / 180
        let yawMax = atan(Float(w) / 2 / f) + extSide * .pi / 180
        let pitchMin = -atan(Float(h) / 2 / f)
        let ny = Int((2 * yawMax / step).rounded(.up))
        let np = Int(((Float.pi / 2 - pitchMin) / step).rounded(.up))
        let dYaw = 2 * yawMax / Float(ny)
        let dPitch = (Float.pi / 2 - pitchMin) / Float(np)
        var total = [Int32](repeating: 0, count: ny * np)
        var farCount = [Int32](repeating: 0, count: ny * np)
        var sum = [SIMD3<Float>](repeating: .zero, count: ny * np)
        for y in 0..<h {
            for x in 0..<w {
                let d = simd_normalize(SIMD3<Float>((Float(x) + 0.5 - cx) / f, -(Float(y) + 0.5 - cy) / f, -1))
                let yaw = atan2(-d.x, -d.z)
                let pitch = asin(d.y)
                guard pitch >= pitchMin else { continue }
                let iy = min(max(Int((yaw + yawMax) / dYaw), 0), ny - 1)
                let ip = min(max(Int((pitch - pitchMin) / dPitch), 0), np - 1)
                let c = ip * ny + iy
                total[c] += 1
                let i = y * w + x
                if far[i] {
                    farCount[c] += 1
                    sum[c] += SIMD3<Float>(Float(rgba[i * 4]), Float(rgba[i * 4 + 1]), Float(rgba[i * 4 + 2])) / 255
                }
            }
        }
        var channels: [[Float]] = []
        var weight = [Float](repeating: 0, count: ny * np)
        for c in 0..<(ny * np) where farCount[c] > 0 { weight[c] = 1 }
        for channel in 0..<3 {
            var value = [Float](repeating: 0, count: ny * np)
            for c in 0..<(ny * np) where farCount[c] > 0 { value[c] = sum[c][channel] / Float(farCount[c]) }
            channels.append(pushPull(value, weight, width: ny, height: np))
        }
        var cells = 0
        for ip in 0..<np {
            let pitch = pitchMin + (Float(ip) + 0.5) * dPitch
            for iy in 0..<ny {
                let yaw = -yawMax + (Float(iy) + 0.5) * dYaw
                let c = ip * ny + iy
                // Saltata se tutta dentro la foto e tutta lontana.
                if total[c] > 0 && farCount[c] == total[c] {
                    var inside = true
                    for sp: Float in [-0.5, 0.5] {
                        for sy: Float in [-0.5, 0.5] {
                            let d = direction(yaw: yaw + sy * dYaw, pitch: pitch + sp * dPitch)
                            let zc = -d.z
                            let u = f * d.x / max(zc, 1e-9) + cx, v = -f * d.y / max(zc, 1e-9) + cy
                            if !(zc > 0 && u >= 0 && u <= Float(w) && v >= 0 && v <= Float(h)) { inside = false }
                        }
                    }
                    if inside { continue }
                }
                var color = SIMD3<Float>(channels[0][c], channels[1][c], channels[2][c])
                if pitch < 0 && farCount[c] == 0 {
                    let t = min(max(-pitch * 180 / .pi / extFogDegrees, 0), 1)
                    color = (1 - t) * color + t * fogColor
                }
                color = simd_clamp(color, SIMD3(repeating: 0), SIMD3(repeating: 1))
                let dir = direction(yaw: yaw, pitch: pitch)
                let eYaw = SIMD3<Float>(-cos(yaw), 0, sin(yaw))
                let ePitch = SIMD3<Float>(sin(yaw) * sin(pitch), cos(pitch), cos(yaw) * sin(pitch))
                let ry = k * extRadius * dYaw * max(cos(pitch), sin(dPitch / 2)) * s
                let rp = k * extRadius * dPitch * s
                let rotation = simd_quatf(simd_float3x3(columns: (eYaw, ePitch, dir)))
                points.append(EncodedSplatPoint(position: dir * extRadius * s, colorSH0: (color - 0.5) / shC0,
                                                opacity: 0.98, scale: SIMD3(ry, rp, rp * 0.3), rotation: rotation))
                cells += 1
            }
        }
        return (points, cells)
    }

    /// Ambiente "Auto" dalla mappa di Depth Anything: cielo (disparità quasi nulla collegata al bordo alto)
    /// ≥ 5% e ciò che confina col cielo lontano (disparità normalizzata mediana < 0,05) -> Paesaggio;
    /// solo cielo -> Esterno; senza cielo -> Interno (tools/landscape_test.py auto_scene).
    static func autoScene(_ depth: DepthMap) -> (scene: Scene, sky: Float, horizon: Float) {
        let (lo, hi) = disparityBounds(depth)
        let w = depth.width, h = depth.height
        let t = depth.values.map { v -> Float in
            let d = v.isFinite ? v : lo
            return min(max((d - lo) / (hi - lo), 0), 1)
        }
        let sky = skyMask(t, width: w, height: h)
        let skyFraction = Float(sky.reduce(0) { $0 + ($1 ? 1 : 0) }) / Float(max(w * h, 1))
        var border: [Float] = []
        for y in 0..<h {
            for x in 0..<w where !sky[y * w + x] {
                let p = y * w + x
                if (x > 0 && sky[p - 1]) || (x < w - 1 && sky[p + 1]) || (y > 0 && sky[p - w]) || (y < h - 1 && sky[p + w]) {
                    border.append(t[p])
                }
            }
        }
        border.sort()
        let horizon = border.isEmpty ? 1 : border[border.count / 2]
        if skyFraction >= autoSky && horizon < autoHorizon { return (.landscape, skyFraction, horizon) }
        if skyFraction >= autoSky { return (.outdoor, skyFraction, horizon) }
        return (.indoor, skyFraction, horizon)
    }
}
