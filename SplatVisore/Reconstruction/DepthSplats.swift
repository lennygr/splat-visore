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

        var id: String { rawValue }

        var label: String {
            switch self {
            case .indoor: return "Interno"
            case .mixed: return "Misto"
            case .outdoor: return "Esterno"
            }
        }

        /// Distanza minima e massima della scena in metri.
        var range: (near: Float, far: Float) {
            switch self {
            case .indoor: return (0.7, 6)
            case .mixed: return (1, 15)
            case .outdoor: return (1.5, 50)
            }
        }
    }

    struct Settings {
        var scene: Scene = .mixed
        /// Lato lungo della griglia di gaussiane (1280 -> circa 1,2 milioni di splat, come SHARP).
        var longSide: Int = 1280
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

        var background: Int { layerSplats.reduce(0, +) }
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
                                device: MTLDevice) throws -> Output {
        let scale = min(1, Double(settings.longSide) / Double(max(image.width, image.height)))
        let gw = max(2, Int((Double(image.width) * scale).rounded()))
        let gh = max(2, Int((Double(image.height) * scale).rounded()))
        let focal = Float((focalLengthPixels > 0 ? focalLengthPixels : 0.8 * Double(max(image.width, image.height))) * scale)

        let rgba = try colors(image, width: gw, height: gh)
        var z = metricDepth(depth, width: gw, height: gh, scene: settings.scene, metric: metric)
        snapEdges(&z, width: gw, height: gh)

        // Strati nascosti: cosa c'è dietro i bordi degli oggetti, visibile muovendo la testa.
        // Ogni strato lavora sull'immagine e sulla profondità "composte" del precedente
        // (primo piano tolto nella zona riempita), e solo dentro la zona riempita prima.
        var timings = Timings()
        var layers: [Layer] = []
        var compositeColors = rgba
        var compositeDepth = z
        var allowed = [Bool](repeating: true, count: gw * gh)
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
        let splatStart = Date()

        // Tetto: gli splat nascosti non superano il 60% dei visibili; altrimenti passo 2×2, raggio doppio.
        let hiddenTotal = layers.reduce(0) { $0 + $1.count }
        let step = Float(hiddenTotal) > 0.6 * Float(gw * gh) ? 2 : 1

        let s = settings.worldScale
        let shC0 = SplatPoint.Color.SH_C0
        let identity = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        let cx = Float(gw) / 2
        let cy = Float(gh) / 2
        let buffer = try MetalBuffer<EncodedSplatPoint>(device: device, capacity: gw * gh + hiddenTotal)
        var written = 0
        for y in 0..<gh {
            for x in 0..<gw {
                let i = y * gw + x
                let depthMeters = z[i]
                let pixel = depthMeters / focal
                // OpenCV: x destra, y giù, z avanti -> progetto: y su, avanti = -z
                let X = (Float(x) + 0.5 - cx) * pixel
                let Y = (Float(y) + 0.5 - cy) * pixel
                let position = SIMD3<Float>(X, -Y, -depthMeters) * s
                let radius = 0.7 * pixel * s
                let color = SIMD3<Float>(Float(rgba[i * 4]), Float(rgba[i * 4 + 1]), Float(rgba[i * 4 + 2])) / 255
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
                    let bgRadius = 0.7 * bgPixel * s * Float(step)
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
        return Output(buffer: buffer,
                      layerSplats: perLayer,
                      lamaCrops: layers.reduce(0) { $0 + $1.crops },
                      inpainted: !layers.isEmpty && layers.allSatisfy(\.inpainted),
                      hiddenStep: step,
                      timings: timings)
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

    /// Disparità relativa -> metri, campionata (bilineare) sulla griglia.
    private static func metricDepth(_ depth: DepthMap, width: Int, height: Int, scene: Scene,
                                    metric: StereoDepth.Fit?) -> [Float] {
        // Estremi robusti (2° e 98° percentile) per ignorare pochi pixel anomali.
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

        let (near, far) = scene.range
        let invNear = 1 / near
        let invFar = 1 / far
        var z = [Float](repeating: far, count: width * height)
        let sx = Float(depth.width) / Float(width)
        let sy = Float(depth.height) / Float(height)
        for y in 0..<height {
            let fy = min(max((Float(y) + 0.5) * sy - 0.5, 0), Float(depth.height - 1))
            let y0 = Int(fy)
            let y1 = min(y0 + 1, depth.height - 1)
            let ty = fy - Float(y0)
            for x in 0..<width {
                let fx = min(max((Float(x) + 0.5) * sx - 0.5, 0), Float(depth.width - 1))
                let x0 = Int(fx)
                let x1 = min(x0 + 1, depth.width - 1)
                let tx = fx - Float(x0)
                let a = depth.values[y0 * depth.width + x0]
                let b = depth.values[y0 * depth.width + x1]
                let c = depth.values[y1 * depth.width + x0]
                let d = depth.values[y1 * depth.width + x1]
                var disparity = (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty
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

    /// Dove la profondità salta di più del 10% nel vicinato 3×3, il pixel va sul lato più vicino.
    /// I valori ≤ 0 (profondità non valida) vengono ignorati.
    static func snapEdges(_ z: inout [Float], width: Int, height: Int) {
        let source = z
        for y in 1..<(height - 1) {
            for x in 1..<(width - 1) {
                let v = source[y * width + x]
                guard v > 0 else { continue }
                var zMin = Float.greatestFiniteMagnitude
                var zMax: Float = 0
                for dy in -1...1 {
                    for dx in -1...1 {
                        let n = source[(y + dy) * width + x + dx]
                        guard n > 0 else { continue }
                        zMin = min(zMin, n)
                        zMax = max(zMax, n)
                    }
                }
                guard zMax - zMin > 0.1 * zMin else { continue }
                z[y * width + x] = (v - zMin) < (zMax - v) ? zMin : zMax
            }
        }
    }
}
