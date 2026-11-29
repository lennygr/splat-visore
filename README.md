# Splat Visore — fasi 1 e 2

App iOS: scatti una foto spaziale con la Fotocamera dell'iPhone, l'app ne ricava una scena 3D
(Gaussian splat) e la mostri in un visore tipo Google Cardboard, con il giroscopio che segue la testa.

> **Codice non ancora compilato.** È stato scritto senza Xcode a disposizione: al primo build
> aspettati qualche errore di compilazione. Incolla gli errori in chat e li correggo.

## Cosa fa questa versione

| Fase | Stato | Dove |
|---|---|---|
| 1. Lettura foto spaziale (coppia stereo, intrinseci, baseline) | fatto | `Spatial/SpatialPhoto.swift` |
| 1. SHARP (Core ML) → splat, con unproiezione corretta | fatto | `Reconstruction/` |
| 1. Scene salvate per riaprirle senza ricalcolo | fatto | `Reconstruction/SceneStore.swift` |
| 2. Vista stereo per il visore (un passaggio per entrambi gli occhi) | fatto | `Rendering/StereoRenderer.swift` |
| 2. Distorsione lenti Cardboard V1 | fatto (porting Swift dell'SDK) | `Rendering/CardboardLens.swift`, `Distortion.metal` |
| 2. Giroscopio + modello del collo + ricentratura | fatto | `Tracking/HeadTracking.swift` |
| 3. ARKit (posizione reale, fotocamera scoperta) | da fare | interfaccia `HeadPoseProvider` già pronta |
| 4. Correzione profondità con la coppia stereo | da fare | i dati stereo sono già in `SpatialPhoto` |
| 4. Gesti "guarda e pizzica" | da fare | |

## Installazione senza Mac (PC Windows) — strada principale

1. **Compilazione:** a ogni push su `main`, GitHub Actions compila l'app su un Mac di GitHub
   (`.github/workflows/build-ipa.yml`). Repository pubblico = compilazioni gratuite.
   Si può anche avviare a mano: tab **Actions** → *Build IPA* → *Run workflow*.
2. **Scarica l'IPA:** link fisso all'ultima build riuscita:
   https://github.com/lennygr/splat-visore/releases/latest/download/SplatVisore.ipa
   (in alternativa: tab Actions → compilazione → *Artifacts* → `SplatVisore-ipa`).
3. **iPhone:** Impostazioni → Privacy e sicurezza → **Modalità sviluppatore** attiva (richiede un riavvio).
4. **PC Windows:** installa **Sideloadly** (o AltStore), collega l'iPhone col cavo, trascina `SplatVisore.ipa`,
   accedi con il tuo Apple ID gratuito e avvia. Poi sull'iPhone: Impostazioni → Generali → VPN e gestione dispositivi → autorizza il tuo Apple ID.
5. **Ogni 7 giorni** l'app scade: rifirma lo stesso IPA con Sideloadly (non serve ricompilare; le scene salvate restano).
   Limite dell'Apple ID gratuito: 3 app installate così contemporaneamente.

## Il modello SHARP (circa 2,7 GB, non incluso)

Si mette nella cartella dell'app sull'iPhone, senza passare dal PC:

1. Sull'iPhone scarica `sharp.mlpackage` da Hugging Face (`pearsonkyle/Sharp-coreml`), meglio come zip.
2. App **File** → estrai lo zip → sposta la cartella `sharp.mlpackage` in **Sul mio iPhone › Splat Visore**.
3. Al primo uso l'app lo compila e lo tiene in cache (il primo avvio è più lento).

Più leggero: la versione float16 (circa metà dimensione, usa meglio il Neural Engine), da convertire con lo script
`convert.py` dello stesso repository e `--precision float16`, partendo da `apple/ml-sharp`.

## Alternativa con un Mac

`brew install xcodegen` → `xcodegen` → apri `SplatVisore.xcodeproj` → Signing & Capabilities → Team = il tuo Apple ID →
esegui sull'iPhone. Il modello si può anche copiare dal Finder (iPhone → File → Splat Visore) o mettere in `SplatVisore/Models/`
prima di `xcodegen` (viene incluso nell'app).

⚠️ **Licenza del modello SHARP: solo ricerca, nessun uso commerciale.** Per una versione da pubblicare va sostituito.

## Come si usa

1. Fotocamera → modalità Spaziale → scatta.
2. App → "Scegli una foto" → attendi (circa un minuto, dipende dal modello).
3. Si apre il visore: metti l'iPhone nel Cardboard. **Tocco** = ricentra lo sguardo, **tocco con due dita** = esci.
4. Le foto normali funzionano lo stesso (focale dagli EXIF).

## Scelte tecniche importanti

- **Unproiezione di SHARP.** Il modello Core ML restituisce le gaussiane in spazio NDC. Lo script di esempio
  `sharp.swift` le salva così come sono; qui applichiamo la stessa trasformazione di `ml-sharp`
  (`predict.py` → `unproject_gaussians`), che si riduce a una scala diagonale `diag(W/2f, H/2f, 1)`.
  La matematica è stata verificata numericamente contro il codice di ml-sharp (errore ~1e-15).
- **Scala del mondo ×10.** MetalSplatter salva le covarianze in Float16: in metri gli splat più piccoli
  (scene vicine) perderebbero precisione. Lavoriamo in decimetri; testa, occhi e collo sono scalati allo stesso modo.
- **MetalSplatter.** La vista stereo non ha richiesto modifiche: usa il percorso multi-vista del Vision Pro
  (vertex amplification su texture array a 2 strati). Unica modifica al fork: un inizializzatore pubblico
  `EncodedSplatPoint(position:colorSH0:opacity:covariance:)` per passare direttamente la covarianza (vedi `MetalSplatter-PATCH.diff`).
- **Cardboard SDK.** Invece di integrare la libreria C++ (CocoaPods + protobuf), la parte necessaria
  (distorsione delle lenti, campo visivo, mesh, modello del collo, DPI dell'iPhone 17 Pro = 460) è portata in Swift
  con gli stessi numeri del visore Cardboard V1. Licenza Apache 2.0, vedi `NOTICE.md`.
- **Occhio usato per SHARP.** L'immagine dell'occhio sinistro: ha intrinseci noti ed è il riferimento della fase 4.

## Cose da verificare al primo test

- Se girando la testa la scena ruota nel verso sbagliato, il problema è in `MotionHeadTracker.deviceFromHead`
  (mappatura assi telefono → testa in orizzontale).
- Se la scena appare schiacciata o stirata, controllare l'unproiezione in `GaussianConversion`.
- Fluidità: con "Splat da tenere" al 50% la scena ha circa 590.000 splat (SHARP ne produce ~1,18 milioni).
  Se scatta, prova 25% o risoluzione occhi 75%.
