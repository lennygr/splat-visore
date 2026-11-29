# Ricerca: Gaussian splat leggeri per il nostro caso (21 novembre 2026)

Obiettivo: scena 3D che nasce da **una foto** (meglio se spaziale), poi migliorabile con **più foto**,
tutto su iPhone 17 Pro, con un budget di circa 1–5 minuti per foto.

## 1. Da una sola foto

| Metodo | Cosa fa | Peso / velocità | Licenza | Uso per noi |
|---|---|---|---|---|
| **SHARP** (Apple, 2025) | Una foto → gaussiane 3D metriche in un passaggio | <1 s su GPU desktop; Core ML fp32 ≈ 2,7 GB, ~1,9 s su M4 Max; ~1,18 milioni di gaussiane | Solo ricerca | Motore attuale (fase 1) |
| **Depth Anything V2 Small** (Core ML di Apple) | Profondità da una foto | 24,8 M parametri, ~34 ms su iPhone 15 Pro Max (Neural Engine) | Apache 2.0 | Sostituto commerciale + anteprima immediata |
| **Splatter Image / Flash3D** | Una gaussiana per pixel, posizionata con la profondità | Leggeri (UNet / profondità monoculare) | da verificare | Schema per costruire gli splat dalla profondità |

**Idea pratica:** appena scelta la foto, anteprima in pochi secondi con Depth Anything V2
(una gaussiana per pixel), poi la sostituiamo con il risultato di SHARP quando è pronto.
La stessa strada diventa la versione commerciale quando togliamo SHARP.

## 2. Dalla coppia stereo (foto spaziale)

- **StereoGaussians (2026)** — il più vicino al nostro caso: da *una* coppia stereo calibrata ricava gaussiane
  in scala metrica. Usa una rete stereo pre-addestrata congelata per la geometria, più un secondo strato di
  gaussiane e una tela allargata per riempire le zone nascoste e quelle fuori inquadratura.
- **StereoSplat (NeurIPS 2026)** — per video stereo: profondità metrica dalla disparità usando focale e baseline.
- **Splatt3R, pixelSplat** — splat da due immagini in un passaggio (anche senza calibrazione).

**Piano leggero per la fase 4 (senza modelli in più):**
1. Disparità tra occhio sinistro e destro con il flusso ottico già incluso in iOS (framework Vision).
2. Profondità = focale × baseline ÷ disparità, solo sui pixel affidabili (bordi netti, oggetti vicini).
3. Adattiamo scala (ed eventuale offset) della profondità di SHARP a quella misurata, in spazio 1/profondità.
4. Ri-scaliamo le gaussiane. Costo: pochi decimi di secondo.

Limite: la baseline è piccola (Apple indica 19,2 mm per le camere dei video spaziali di iPhone 15 Pro),
quindi la misura è utile soprattutto entro pochi metri.

## 3. Da più foto (versione 2.0)

| Metodo | Dove | Note |
|---|---|---|
| **PocketGS (2026)** | iPhone | Addestramento 3DGS sul telefono: ~4 min su iPhone 15 (500 iterazioni), memoria < 3 GB. Coincide col budget di ~5 min per foto. |
| **Apprendimento continuo su dispositivi edge** (Politecnico di Torino) | iPhone | Aggiornamenti incrementali senza "dimenticare" le zone già ricostruite: è il modello "una foto alla volta". |
| **PocketSplat (2026)** | iPhone | Ricostruzione in un passaggio da più viste, con un tetto esplicito al numero di gaussiane. |
| **AnySplat (2025)** | Mac | Foto senza pose → gaussiane + posizione di ogni foto in un passaggio. MIT. Pensato per PyTorch/CUDA: va provato su Mac. |

MetalSplatter gestisce già i **chunk** (aggiungi / attiva / disattiva senza scatti): ogni foto può essere un chunk,
e il miglioramento graduale (prima foto 1 min, seconda 2 min…) si innesta qui.

## 4. Rendering sul telefono

- **Mobile-GS (2026)**: 3DGS in tempo reale su mobile (127 FPS, 4,6 MB) con potatura e compressione.
  Idee utili se la vista stereo (due occhi) non regge il numero di splat di SHARP.

## Fonti

- SHARP: https://github.com/apple/ml-sharp — licenza modello: https://github.com/apple/ml-sharp/blob/main/LICENSE_MODEL
- SHARP Core ML: https://huggingface.co/pearsonkyle/Sharp-coreml
- Depth Anything V2 Core ML: https://huggingface.co/apple/coreml-depth-anything-v2-small
- Single-image 3DGS (Splatter Image): https://3dgaussiansplattingcourse.com/single_image_3dgs
- StereoGaussians: https://arxiv.org/pdf/2609.38592
- StereoSplat: https://neurips.cc/virtual/2026/poster/153656
- Splatt3R: https://arxiv.org/abs/2408.13912 — pixelSplat: https://arxiv.org/abs/2312.12337
- PocketGS: https://arxiv.org/abs/2601.17354
- Apprendimento continuo su edge (PoliTo): https://arxiv.org/pdf/2603.08499
- PocketSplat: https://arxiv.org/html/2610.03192v1
- AnySplat: https://arxiv.org/abs/2505.23716 — modello MIT: https://huggingface.co/lhjiang/anysplat
- Mobile-GS: https://www.alphaxiv.org/abs/2603.11531
- Foto spaziali (Apple): https://developer.apple.com/documentation/imageio/creating-spatial-photos-and-videos-with-spatial-metadata
  e https://developer.apple.com/documentation/imageio/writing-spatial-photos
- Indici occhio sinistro/destro (forum Apple): https://developer.apple.com/forums/thread/765396
- Cardboard SDK: https://github.com/googlevr/cardboard — MetalSplatter: https://github.com/scier/MetalSplatter
