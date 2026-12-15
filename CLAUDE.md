# SplatVisore — note per Claude Code

App iOS (Swift, SwiftUI, Metal) per esplorare scene Gaussian splat in un visore stile Cardboard autocostruito, con la fotocamera posteriore scoperta. Proprietario: Leonardo (lennygr). Obiettivo: app **vendibile**.

## Regole di lavoro con l'utente

- Rispondi in italiano, breve, senza preamboli né riepiloghi finali; massimo 4 punti quando bastano.
- Modifica minima necessaria; non toccare codice estraneo alla richiesta.
- Riporta solo: risultato, modifiche, verifica, errori irrisolti.
- **Invia sempre i file prodotti (l'IPA) direttamente in chat come allegato**, non solo il link o il percorso.
- **Non cancellare mai file sul PC dell'utente senza il suo permesso.**
- Solo codice e modelli con licenza compatibile con la vendita (vedi "Licenze").
- L'utente non ha un Mac: non può compilare né leggere log di Xcode. Ha un iPhone 17 Pro (LiDAR, 12 GB RAM) e un PC Windows.

## Compilazione e consegna

- Ogni push su `main` avvia `.github/workflows/build-ipa.yml`: scarica i modelli da Hugging Face, XcodeGen, build, IPA **non firmato** pubblicato nella release con tag `latest-build`.
- I Mac Apple Silicon di GitHub sono spesso saturi ("job was not acquired by Runner"). In quel caso avvia a mano su Intel:
  `gh workflow run build-ipa.yml -R lennygr/splat-visore --ref main -f runner=macos-15-intel`
- Scaricare l'IPA:
  ```
  id=$(gh api repos/lennygr/splat-visore/releases/tags/latest-build -q '.assets[] | select(.name=="SplatVisore.ipa") | .id')
  gh api -H "Accept: application/octet-stream" repos/lennygr/splat-visore/releases/assets/$id > SplatVisore-vNN.ipa
  ```
- **Scarica sempre nella cartella Download dell'utente** (`C:\Users\Leonardo Granero\Downloads`), mai in cartelle temporanee.
- Il repo è pubblico: in alternativa a `gh`, l'IPA si scarica anche da `https://github.com/lennygr/splat-visore/releases/download/latest-build/SplatVisore.ipa` e lo stato della Action si legge dall'API pubblica (i log invece richiedono `gh` autenticato; sul PC `gh` è in `C:\Program Files\GitHub CLI\gh.exe`).
- Rinomina l'IPA con la versione (ultima consegnata: **v17**, commit 99b140f) e mandalo in chat.
- L'utente installa con Sideloadly e Apple ID gratuito (firma valida 7 giorni).
- Nessun test locale possibile: verifica che compili guardando il log della Action (`gh run view --log-failed`). Se `gh` non è autenticato: gli errori di compilazione compaiono come annotazioni, leggibili senza login da `https://api.github.com/repos/lennygr/splat-visore/check-runs/<job_id>/annotations` (job id da `.../actions/runs/<run_id>/jobs`). Per la logica numerica usa script Python/numpy di prova.

## Architettura

| Cartella | Contenuto |
|---|---|
| `App/` | `AppModel` (pipeline: foto → profondità → splat; import; cattura; v16: `Job` con le fasi vere, `Ambient` con Auto), `ContentView` (v16: TabView Crea/Scene/Impostazioni), `PhotoFlowView`, `ProgressScreen`, `ScenesView`, `SettingsView` (+ Avanzate, Moebius, Come si usa, Licenze), `Theme`, `VRView` (visore, gesti, pizzico) |
| `Reconstruction/` | v17: `WorldGenerator` (Genera mondo: panorama a 360°, Documents/Generati/lavoro); `FillModels` (v14: chi riempie cosa, LaMa/Moebius/Depth Anything in memoria, diagnostica), `MoebiusInpainter` (Moebius via MoebiusMLX, varianti, `MoebiusDownloader`), `DepthModel` (Depth Anything V2 Small, ingresso fisso 518×392: le foto verticali vengono ruotate e poi `rotateBack`), `DepthSplats` (mappa di profondità → gaussiane; v15: `guidedDisparity`, `snapEdges` raggio 2, `skinMask`, dischi del pavimento stesi, `PhotoBasis` per Crea mondo; strati nascosti dietro i bordi con `fillLayer`), `WorldGeometry` (`FloorPlane` RANSAC, `WalkZone`, `FogColor`), `WorldBuilder` (Crea mondo, lavoro a passi in Documents/Mondi/lavoro), `StereoDepth` (scala metrica da foto spaziali con flusso ottico Vision), `Inpainter` (protocollo `CropInpainter` con ritagli comuni + `LaMaInpainter` 512×512), `SplatImporter` (PLY/SPZ/.splat), `SharpModel` (SHARP, solo ricerca) |
| `Capture/` | `CaptureView` (cattura guidata ARKit+LiDAR con 36 pallini), `SceneFusion` (fusione degli scatti in un'unica nuvola di splat, griglia di voxel anti-doppioni) |
| `Rendering/` | `StereoRenderer` (due occhi, MetalSplatter, amplificazione dei vertici; v15: occhi alla densità nativa al centro della lente, nebbia, taglio degli splat lontani sotto 50 fps), `CardboardLens` (porting del Cardboard SDK: FOV, mesh di distorsione, modello del collo), `Distortion.metal` |
| `Tracking/` | `HeadTracking` (ARKit 6DoF con ricaduta su CoreMotion, `WalkingTracker`), `PinchDetector` (Vision hand pose) |
| `MetalSplatter/` | fork di MetalSplatter con SplatIO/PLYIO; v15: nebbia e `cullDistance` nello shader (`SplatProcessing.metal`, `ShaderCommon.h`, `SplatRenderer.swift`), lettura dei campi di `EncodedSplatPoint` (marcati `[SplatVisore]`) |

Convenzioni:
- Coordinate del progetto: y su, avanti = −z. Da OpenCV (y giù, z avanti) si passa con una rotazione di 180° attorno a x.
- Scala del mondo ×10 (`worldScale`, decimetri) perché le covarianze sono Float16.
- ARKit: assi della camera = assi della testa in `.landscapeRight`; in `.landscapeLeft` ruotati di 180° attorno a z.
- Modelli in `SplatVisore/Models/` (scaricati dalla Action, non nel repo): `DepthAnythingV2SmallF16.mlpackage`, `LaMa.mlpackage`.

## Licenze

- Ok per la vendita: Moebius (hustvl/Moebius, codice e pesi Apache 2.0, uso commerciale dichiarato), Moebius-MLX (Apache 2.0 / MIT, con mlx-swift MIT e swift-transformers Apache 2.0), VAE di SDXL (stabilityai/sdxl-vae, MIT, tramite PixelHacker Apache 2.0), Depth Anything V2 Small (Apache 2.0), LaMa Core ML `Dadm-n/lama-dilated-coreml` (Apache 2.0), Cardboard SDK (Apache 2.0), MetalSplatter (MIT), Brush e msplat (Apache), SuperSplat (MIT).
- **Da verificare per la vendita**: la variante Moebius `ft_places2` è rifinita su Places2, dataset solo per ricerca/non commerciale → per la versione in vendita usare `pretrained` (o chiarire). Pesi MLX q4 di iky1e (Apache 2.0), scaricati dall'app, non nell'IPA.
- **Non usare**: SHARP (licenza apple-amlr, solo ricerca: va tolto dalla versione in vendita), Depth Pro / Depth Pro 2, codice Inria 3DGS, pesi Lyra 2.0 (solo ricerca), LichtFeld (GPL-3.0).
- Fuori gioco: World API di Marble (chiude l'8 gennaio 2027).
- Crediti in `NOTICE.md`.

## v17: "Genera mondo" (da provare)

Da una foto un mondo a 360°: le parti fuori dalla foto le inventa Moebius (voluto, a differenza di "Mondo dalla foto"). Solo modelli già presenti (Moebius, Depth Anything), nessun cloud. Metodo "prima il panorama, poi il 3D" (idea di PanoDreamer, reimplementata). Stessi nomi e parametri in `Reconstruction/WorldGenerator.swift` e `tools/genworld_test.py`.

### Pipeline
- 0. Foto 3D come la v16 (salvata anche lei; ora salva anche `<id>.rgba` e `skyInverse` nel `.basis`). FOV dall'EXIF, altrimenti 65°. Livellamento: pavimento (normale su +y, avanti della foto a yaw 0); senza pavimento rollio da `VNDetectHorizonRequest` (−angolo) e beccheggio dal confine del cielo (90° percentile della riga, ±15°); altrimenti 0.
- 1. Panorama colore 3072×1536; tasselli 512×512, FOV 60°, `tilePlan`: orizzonte −30, +30, … ±150, 180; anello +45° (0, −45, 45, … 180) e zenit; anello −45° e nadir = 29 tasselli (+ passi spezzati). Noto < 40% → prima un tassello a metà strada dal più vicino già fatto (max 3 livelli). Maschera = ignoti allargati di 3 px; Moebius pasteBack, 8 passi, guidance 2, seme = seme del mondo + indice; guadagno e offset per canale sull'anello noto; riproiezione degli ignoti + fascia della maschera (peso 1 − 0,9 r² dal centro × rampa); oltre |yaw| 165° scrivono solo il tassello di chiusura (180°) e i poli (`closeGap` 15°). Salvataggio dopo ogni tassello.
- 2. Profondità: Depth Anything sugli stessi tasselli (due fasce 512×384), `robustAffine` in disparità planare sui pixel già noti (foto, poi tasselli), fusione sfumata; chiusura: offset sinistra/destra a scala comune raccordati lungo x. Lontano (strato a 360° a 450 m, celle 2×2 px): disparità < max(1/`farThreshold`, cielo della foto) oppure stima "come il lontano già noto nella fascia" (≤ mediana + 3σ). Interno: disparità ≥ 1/6 m (la stanza si chiude). Residui: push-pull con giro in x.
- 3. Splat: foto 3D livellata a piena risoluzione (con i suoi strati nascosti) + strato lontano della foto senza estensione; il resto del panorama = dischi dal centro (v16: tangenti oltre 60°, altrimenti perpendicolari al raggio), una colonna ogni round(1/cos pitch), `snapEdges` sul raggio (pelli tenute: niente fessure al bordo della foto); tetto 3 M generati (oltre: passo 2). Generati in `generatedLayer`, magenta con "Evidenzia riempimento".
- 4. Camminata: `WorldBuilder.preparePanorama` (pavimento a −altezza camera su tutta la scena; altezza dal pavimento della foto o dal piano orizzontale più popolato del panorama), "Quanto in giro": Guardarmi attorno (niente camminata, zona 1×1 m), Qualche passo (raggio 1,5 m, passo 0,75; predefinito, max 60 viste), Camminare (zona intera; Interno = stanza, Esterno 10 m, Paesaggio 5 m; max 120 viste); 6 viste ogni 60°; i pixel che guardano lo strato lontano contano come coperti (`farMark`); buchi chiusi → Moebius, aperti → nebbia; sollevamento dietro la superficie del panorama (finestra di raggio sigma).
- Scena "Generato – data" (`source` "generated", `photoID`, `seed`, `roam`; `fogDistance` nil, zona), panorama `<id>.panorgb` (RGB8) + `<id>.panodepth` (raggio Float32, 0 = lontano) + `<id>.pano.jpg`, miniatura = ritaglio 90°×67° del panorama. Scene: filtro "Generati", azione "Rigenera (altra variante)" (seme nuovo, stessa foto 3D: serve che esista ancora).
- Avanzamento: "Panorama k/N" (anteprima del panorama che si riempie), "Profondità k/N", "Splat", "Camminata k/N", "Salvataggio". Pausa in background, "Mondo generato in sospeso" → Riprendi. Annulla o memoria insufficiente → mondo parziale (i buchi restano nebbia, niente camminata). Stima: chiamate (31 + camminata stimata 0/30/80) × s/chiamata misurati (`gen.moebiusSeconds`, 10 s la prima volta).
- Moebius e Depth Anything uno alla volta nel panorama; nella camminata come la v15 (entrambi caricati). Deviazioni: zona minima per "Guardarmi attorno"; tetto viste 60/120.

### Prova numpy `tools/genworld_test.py` (panorama 768×384 e tasselli 128: stessi px/°)
- Stanza 5×4×2,7 m (pareti a trame diverse, tavolo, armadio alle spalle), foto 60–65°, oracolo: 31 chiamate (29 + 2 spezzati), copertura 100%; cuciture 0,92× grezze / 0,99× rispetto al vero; profondità dei generati errore mediano 2,45%, salto alla chiusura 2,35%; PSNR dal punto di scatto 33,61 dB (foto sola 33,88); 0 direzioni nere; camminata (Qualche passo, 18 viste): buchi chiusi 0,95% → 0,88% su 50 posizioni (p90 2,05%) → OK. Moebius: 41 chiamate, stima 6,8 min a 10 s.
- Esterno (prato, strada, 11 edifici a 20–60 m, cielo): copertura 100%; cuciture 0,78× / 1,01×; profondità 2,21%, chiusura 1,38%, cielo/lontano trovato 99,7%, vicino scambiato 0,08%; PSNR 31,23 dB (foto 31,30); 0 neri; camminata (54 viste): 0,78% → 0,59% (p90 1,29%) → OK. Moebius: 83 chiamate, stima 13,8 min.
- Push-pull al posto dell'oracolo: cuciture 0,49× (stanza) e 1,75× (esterno: solo informativo, la soglia vale con l'oracolo), stessi numeri di profondità.
- `world_test.py` e `landscape_test.py` invariati (30,28 dB, 0,49 → 0,36%; Paesaggio 32,16 dB, vuoti 0,04%, 0 px, 0 neri). `landscape_test.render_layers` ora regge viste senza strato lontano.
- Limiti: verità a terra sintetica; Moebius vero non eseguibile in Python (oracolo = tassello vero); i buchi chiusi restano sopra l'1% nelle posizioni peggiori (p90).

### Limiti attesi
- Ripetizioni (Moebius tende a ripetere motivi tra tasselli vicini), cuciture alle spalle (chiusura a 180°) e ai poli; il contenuto inventato può non essere coerente con la foto.
- Tempi: ~31 chiamate a Moebius per il panorama + fino a ~30 (Qualche passo) o ~80 (Camminare); a 10 s/chiamata 10–20 min.
- Splat: foto ~3 M + generati fino a 3 M: possibile calo di fps (taglio dei lontani sotto 50 fps).

### Da provare sul telefono (v17)
- Un interno e un paesaggio con "Genera mondo", "Quanto in giro" su Qualche passo: guardare alle spalle, in alto e in basso, poi fare 1–2 passi.
- Riportare: tempi (totale e s/chiamata), Dettagli dell'avanzamento (righe "Genera mondo: …" e "Mondo: …"), dove si vedono cuciture o ripetizioni, fps.
- Provare anche "Rigenera (altra variante)" e la ripresa dopo aver chiuso l'app.

## v16: nuova interfaccia e visore senza zebra, montagne ferme, mai nero (da provare)

### Schermate (SwiftUI, tema scuro fisso in `Theme.swift`)
- `ContentView`: TabView **Crea** (plus.circle), **Scene** (square.grid.2x2), **Impostazioni** (gearshape); avanzamento (`ProgressScreen`) e visore a schermo intero.
- **Crea** (`CreateView`): riquadro "Mondo in sospeso" con Riprendi (tieni premuto: scarta); schede Foto 3D, Mondo dalla foto, Genera mondo (NUOVO, attiva dalla v17), Cattura ambiente; "Importa PLY / SPZ".
- **Foto 3D / Mondo dalla foto** (`PhotoFlowView`): anteprima con "Foto spaziale/normale · L × A", Galleria (PhotosPicker) e Scatta (`CameraPicker`, JPEG dritto con EXIF), Ambiente Auto/Interno/Esterno/Paesaggio (chiave `depthScene`; "mixed" della v15 → Auto), pulsante con stima del tempo. Mondo dalla foto = foto 3D + Crea mondo in un solo avanzamento. Riempimento Moebius scelto ma non scaricato → "Serve il modello Moebius" Scarica/Annulla.
- **Avanzamento** (`ProgressScreen`, dati in `AppModel.job`): fasi vere (foto: preparo, modello, profondità, ricostruisco dietro gli oggetti, splat e sfondo lontano, salvo; mondo: zona, viste "k di N · fase", salvo; anche cattura e importazione), percentuale e tempo rimasto dalle durate dell'ultima volta (`job.<fase>` in UserDefaults), Modalità notte, Annulla (foto scartata, mondo parziale salvato), poi "Apri nel visore" / "Fatto" + Dettagli (il vecchio messaggio di stato).
- **Scene** (`ScenesView`): filtri Tutte/Foto 3D/Mondi/Catture/Importate (`SavedScene.kind`, dedotto per le scene vecchie), griglia a 2 colonne con miniatura (`<id>.jpg`: dalla foto, o dal primo fotogramma del visore per catture, importazioni e scene vecchie), foglio azioni: Apri, Crea mondo da questa (solo Foto 3D con `.basis`, altrimenti nota "rifai la foto 3D"), Rinomina, Elimina con conferma.
- **Impostazioni** (`SettingsView`): Visore e movimento; Modelli AI (Depth Anything e LaMa inclusi, Moebius con variante, Scarica con ripresa, Elimina); Altro: Avanzate (riempimento Automatico/LaMa/Moebius, ritagli, profondità del riempimento, quanto ti muovi, passo del mondo, splat da tenere, dettaglio cattura, import girato; Prove: Evidenzia riempimento, SHARP sperimentale con Calcolo SHARP; Ripristina valori consigliati), Come si usa, Licenze (`NOTICE.md` nel bundle).
- Chiavi UserDefaults della v15 invariate; nuove: `job.*`. `FillMethod.auto` (predefinito): Moebius se scaricato (FillModels passa a LaMa se la memoria non basta), altrimenti LaMa.

### Visore (stessi nomi in `DepthSplats` e `tools/landscape_test.py`)
- **Strisce a zebra**: erano i dischi rivolti alla camera visti di sbieco, più `snapEdges`/pelle che sulle pendenze vicino all'orizzonte (salto > 10% per pixel) creavano gradini e buchi. Ora `depthEdges`: salto = passo di disparità > 6% e > 3 × il più piccolo dei passi a due pixel (su un piano la disparità è lineare); `snapEdges` e `skinMask` solo sui salti; `surfaceNormals` da disparità lisciata 7×7 senza attraversare salti; oltre 60° tra normale e raggio il disco va sul piano tangente, allungato 1/cos(θ) (max 4×). Deviazione: sotto i 60° il disco resta rivolto alla camera (tutto tangente costava 0,2 dB in world_test: 29,93 < 30).
- **Paesaggio e lontano**: `Scene.landscape` 2–2000 m; `farThreshold` 200 m (Esterno 150 m). Cielo (`skyMask`: disparità normalizzata < 0,01 collegata al bordo alto) e oltre soglia → `farLayer`: pixel su un piano a 300 m, celle di 1° fino allo zenit e ±40° oltre i lati a 450 m (push-pull dei colori lontani; sotto l'orizzonte sfumatura verso la nebbia fino a −10°). Chunk con `layerFlags` = lontano: lo shader usa la sola rotazione della vista (niente parallasse), niente nebbia né taglio. "Disegnato per primo": ottenuto con l'ordinamento (300–450 m, dietro allo strato vicino ≤ 200 m); senza buffer di profondità, nessuna scrittura di profondità.
- **Mai nero**: fondo = colore di nebbia in tutte le scene (catture, importazioni e scene vecchie: calcolato dagli splat all'apertura e salvato).
- **Nebbia**: a distanza solo sui chunk `generatedLayer` (splat di Crea mondo); fuori zona (fogBoost) su tutto tranne lo strato lontano. **Immagine spenta**: nella v15 la nebbia a distanza dei mondi (Esterno D 40 m) colpiva anche gli splat della foto: in landscape_test nebbia media 38%, contrasto al 79%, PSNR 18,3 dB. Le foto 3D v15 non avevano nebbia a distanza: se il video era una foto 3D (non un mondo) la causa è un'altra (da verificare: foto P3 convertite in sRGB).
- File delle scene: `[noti][generati][lontani]` con `generatedCount`/`farCount` nel JSON; `WorldBuilder` tiene lo strato lontano fuori dalle viste e non solleva splat davanti al cielo.
- "Auto" (`DepthSplats.autoScene` sulla mappa di Depth Anything): cielo ≥ 5% e ciò che confina col cielo a disparità normalizzata mediana < 0,05 → Paesaggio; solo cielo → Esterno; altrimenti Interno.

### Prove numpy
- `tools/landscape_test.py` (pendio 0–150 m, montagne a 2–10 km, cielo; foto 320×240): Auto → Paesaggio, stanza → Interno.
  - v15 Esterno: PSNR 23,05 dB (7% scartati a pelle), pixel vuoti sul pendio da ±1 m con yaw 30–60° medio 8,6%, peggiore 17,1%; montagne a 48 m: 10,5 px di spostamento camminando 2 m.
  - v16 Paesaggio: a) vuoti sul pendio medio 0,01%, peggiore 0,04% (< 1%); b) strato lontano 0,000 px, montagne e cielo nello strato lontano 100%, terreno 0,08%; c) 152 mila direzioni, 0 neri, 0 scoperti; d) PSNR 32,16 dB. Esterno: 0,04% / 0 px / 0 / 32,38 dB.
  - Limite: vuoti misurati rispetto alla superficie ricostruita (non a quella vera: la profondità stimata è distorta).
- `tools/world_test.py` (ora con la logica v16): PSNR dal punto di scatto 30,28 dB (v15 30,13), buchi chiusi 0,49% → 0,36% (v15 0,52 → 0,34; p90 0,82%), errore di profondità 2,61% (v15 2,64%), generati fuori foto 0 → OK.

### Da provare sul telefono (v16)
- Stessa foto di montagna con Ambiente Auto (controllare che dica "Auto: Paesaggio") e con Paesaggio: camminare 1–2 m, guardare il pendio di lato (strisce?), il bordo della foto (nero?) e se montagne e cielo restano fermi; colori (ancora spenti?).
- Un interno con Foto 3D e con Mondo dalla foto.
- Giro completo dell'interfaccia: filtri, miniature (anche delle scene vecchie dopo averle aperte), rinomina, elimina, Moebius scarica/elimina, Avanzate, Ripristina.
- Chiedere: Dettagli dell'avanzamento (righe "Griglia…", "Strato lontano…"), fps percepiti con lo strato lontano.

## v15: scena da foto e "Crea mondo"

Obiettivo dell'utente: CAMMINARE nel mondo creato da una foto (spaziale o normale). Dove la foto non dice nulla: NEBBIA, niente invenzioni; Moebius solo per i buchi chiusi dietro gli oggetti. Difetti della v14 (in ordine): strisce stirate guardando di lato, buchi dietro gli oggetti, poca nitidezza. LaMa e Moebius nella v14: nessuna differenza evidente.

### Parte A — qualità della scena da foto (tutte le foto)
- Strisce: la causa era la profondità di Depth Anything (518×392) ingrandita in modo bilineare → rampe di 3–5 pixel tra primo piano e sfondo che `snapEdges` 3×3 al 10% non vedeva (ogni passo < 10%). Ora: `guidedDisparity` (joint bilateral 3×3, sigma 0,8 px bassi, colore 0,08), `snapEdges` raggio 2, `skinMask` (normale su profondità lisciata 7×7 solo tra vicini continui, angolo > 75° o salto > 6% su entrambi i lati → scartato; il pavimento RANSAC è esente e i suoi dischi sono stesi lungo il pavimento, allungati al massimo 4×). Gli splat scartati diventano buchi coperti dagli strati v13/v14 e da Crea mondo.
- Nitidezza, valori v14 → v15: griglia 1280 di lato lungo (~1,2 M splat) → risoluzione della foto (2048, ~3,1 M, tetto 3,2 M pixel e 4,5 M splat con gli strati); disco 0,7 → 0,6 × impronta (MetalSplatter aggiunge 0,3 px² di filtro); occhio 1206 px = 0,95× la densità nativa al centro della lente (760 px per unità di tangente × 1,68) → 1276 px = 1,0×; distorsione già con campionamento lineare. Sotto i 50 fps si tagliano gli splat lontani (30 m, −15% ogni 0,5 s, minimo 3 m).
- Stato della foto: "Griglia W×H, scartati a pelle K (x%), pavimento trovato (camera a h m), dischi stesi sul pavimento F."

### Parte B — "Crea mondo" (sezione nel menu, dopo la foto 3D)
- Zona percorribile: pavimento RANSAC (normale entro 35° dall'alto, camera 0,3–3 m sopra, inlier 1 cm + 2% della profondità, ≥ 3%), celle da 0,25 m + margine 0,5 m, raggio massimo 15 m; senza pavimento: disco di 2 m di diametro davanti al punto di scatto. Il mondo viene livellato (normale del pavimento su +y).
- Viste: griglia sulla zona (passo 0,5/0,75/1 m, predefinito 0,75), senza ostacoli entro 0,35 m, all'altezza della camera; yaw −35°/0°/+35°, 512×512, FOV 60°; dal punto di scatto verso l'esterno, tetto 60 viste; stima del tempo prima di iniziare (ultima misura, 15 s/vista la prima volta).
- Per vista: z-buffer di dischi (0,75 × impronta, max 12 px), fessure chiuse (≥ 5 vicini su 8, 2 giri), buchi < 0,05% della vista = fessure. CHIUSO se ≥ 70% del contorno tocca pixel noti (il bordo dell'immagine conta come non noto) e ≤ 1% dei pixel (profondità push-pull) cade fuori dalla foto. Solo i chiusi: Moebius (maschera +3 px, pasteBack; senza Moebius LaMa, poi push-pull), guadagno e offset per canale sull'anello. Profondità: Depth Anything su DUE fasce 512×384 (righe 0–383 e 128–511, ognuna per la sua metà; deviazione dalla richiesta: la sola fascia centrale lasciava fuori il 31% dei buchi), `robustAffine` della v14, residuo > 8% o < 200 punti → fascia scartata (vista scartata se lo sono entrambe), poi solo offset per buco sull'anello di 4 px (≥ 40 punti). Sollevamento: dentro la foto e dietro le superfici della foto sotto il disco (finestra di raggio sigma); fino al 5% davanti → spinto 1% dietro lungo il raggio della foto, oltre scartato; voxel anti-doppioni a più livelli; dischi rivolti alla vista; magenta con "Evidenzia riempimento".
- Nebbia: colore = media della foto schiarita a metà verso il bianco; sfondo di tutte le foto 3D v15; nei mondi anche a distanza 1 − exp(−d/D) con D = 8 m Interno, 20 m Misto, 40 m Esterno (shader di MetalSplatter). Fuori dalla zona la nebbia si infittisce (piena a 0,5 m) e la posizione si ferma dolcemente (al massimo 0,3 m oltre il bordo); camminando col gesto non si esce.
- Esecuzione: salvataggio dopo ogni vista (Documents/Mondi/lavoro: state.json + generated.bin); app in background → pausa, al ritorno riprende; se l'app si chiude, "Riprendi il mondo". Schermo sempre acceso, "Modalità notte" (nero, luminosità al minimo). Annulla o memoria insufficiente → mondo parziale salvato. Moebius e Depth Anything caricati come nella v14.
- Salvataggio: scena "Mondo – <data>" con zona (`.zone`), nebbia e `isWorld`. Le foto 3D v15 salvano `.basis` + `.depth` (profondità della griglia) per poter creare il mondo dopo.
- Stato finale: "Mondo: N viste (S scartate), zona A m², buchi chiusi riempiti X%, nebbia Y% delle direzioni, splat T (generati G); tempi a s/vista, totale c min; memoria di picco M MB. Riempimento: …" + note.

### Prova numpy `tools/world_test.py` (stanza 5×4×2,7 m, tavolo e sedia, una foto 400×300, viste 128×128)
- Profondità "Depth Anything": disparità vera a 1/2,5 della risoluzione, scala/offset ±20%, rumore 3%.
- v14 (bilineare, aggancio 3×3, raggio 0,7): PSNR dal punto di scatto 30,13 dB, splat a pelle 833 (0,7%). v15: scartati 313 (0,3%), a pelle rimasti 0; pavimento: camera 1,44 m (vera 1,50, la differenza è la distorsione della profondità), errore della normale 4,2°.
- Raggio del disco: 0,5 → 31,6 dB, 0,6 → 30,1, 0,65 → 29,5, 0,7 → 28,9 (prima di Crea mondo). Limite: i vicini più vicini su superfici inclinate coprono ~47% del pixel (filtro 0,3 px² di MetalSplatter); con la profondità VERA il PSNR è 29,0.
- Crea mondo con oracolo: zona 9,9 m², 27 viste (0 scartate), buchi chiusi riempiti 100%, PSNR dal punto di scatto 30,13 dB (soglia 30) OK, 50 posizioni: pixel nei buchi chiusi 0,52% → 0,34% (p90 0,95%, soglia 1%) OK, errore di profondità delle zone generate 2,6% medio (soglia 5%) OK, splat generati fuori dalla foto 0 OK. Push-pull: stessi numeri geometrici, PSNR 30,13 dB.
- Limite della prova: la stanza vista da 1,5 m ha pochi buchi chiusi; l'inpainter vero (Moebius) non è eseguibile in Python.

### Da provare sul telefono (v15)
- Stessa foto della garage prima (v14) e dopo: guardare di lato (strisce), camminare 1–2 m, "Evidenzia riempimento" attivo; poi Crea mondo dalla stessa foto e camminare nella zona.
- Chiedere: messaggio di stato della foto (griglia, scarti, pavimento) e di Crea mondo (viste, tempi, memoria, note), fps percepiti, se la nebbia ai bordi va bene, se l'arresto al bordo della zona è naturale.

## Roadmap
- v17: "Genera mondo" fatto (da provare).
- Poi: panorama (più direzioni da una posizione); più foto / video (VGGT-1B-Commercial da valutare per pose e profondità).

## Problemi aperti (feedback sulla v11)

### 1. Zone buie solo nell'occhio sinistro, sul lato sinistro
Con l'occhio destro "dritto", il sinistro vede zone buie a sinistra.
- Con Cardboard V1 e lo schermo dell'iPhone 17 Pro tutti i semi-FOV escono a 40°, quindi lo scambio sinistra/destra in `CardboardLens.fieldOfView` non crea asimmetria; anche la mesh di distorsione è simmetrica (ogni occhio copre circa dal 9,6% al 50% dello schermo).
- Ipotesi più probabili: (a) il telefono non è centrato nel visore (spostato per scoprire la fotocamera), quindi la lente sinistra guarda oltre il bordo della mesh; (b) è il bordo della scena da foto singola (FOV della foto più stretto degli 80° del visore).
- **Prima diagnosi**: chiedere uno screenshot dell'iPhone in modalità visore. Se il nero è nell'immagine renderizzata è software; se non c'è è ottica/posizionamento → aggiungere nelle impostazioni uno spostamento orizzontale del telefono (offset in mm applicato a `lensCenterFraction`/`viewportParameters`) e/o la distanza tra le lenti regolabile.

### 2. "Guarda e pizzica" funziona solo con la mano esattamente davanti alla fotocamera
- `PinchDetector.detect` richiede polso e base dell'indice con confidenza > 0,3: con la mano vicina il polso esce spesso dall'inquadratura e la mano viene scartata del tutto (`return (false, false)`).
- Correzioni: non richiedere il polso; misurare la grandezza della mano con altri giunti (es. indexMCP–indexPIP, thumbIP–thumbTip) o usare la distanza assoluta normalizzata; abbassare le soglie; verificare l'orientamento passato a Vision (`.up` in landscapeRight, `.down` in landscapeLeft).
- **v12 (da provare)**: polso non più obbligatorio; grandezza della mano = mediana di più ossa visibili (polso–indice, falangi di indice, medio e pollice); soglie di confidenza 0,3/0,2; ~0,27 s di tolleranza se Vision perde la mano durante un pizzico. Orientamento verificato (`.up`/`.down`).
- Limite fisico: ARKit usa la fotocamera grandangolare (~±25° in verticale); una mano all'altezza del petto non si vede. Valutare un'alternativa: telecomando Bluetooth economico, tocco sul visore, permanenza dello sguardo.

### 3. Il riempimento dietro gli oggetti (foto singola) non funziona
- Fino alla v12: un solo anello di raggio fisso (max(8, 4% del lato lungo)) con profondità costante e LaMa su tutta la foto a 512×512 → buchi spostandosi di decine di cm.
- **v13 (da provare)**, schema di Shih et al. 2020 reimplementato (nessun codice loro: il repo include EdgeConnect, CC BY-NC):
  - impostazione "Quanto ti muovi" (`maxTravel` 0,25/0,5/1 m): raggio per ogni seme = clamp(1,2·f·maxTravel·(1/z_n − 1/z_f), 8, 35% del lato lungo); BFS in ordine di distanza, vince il bordo più vicino;
  - profondità dello sfondo: push-pull sulla disparità, per gruppi di profondità (fasce del 25%), usando solo il contesto collegato ai semi entro il 2% del lato senza attraversare altri salti; vincolo ≥ 1,08 × primo piano;
  - LaMa a ritagli a risoluzione piena (componenti + margine, max 16), maschera allargata di 3 px;
  - fino a 2 strati (`maxLayers`); tetto nascosti 60% dei visibili, poi passo 2×2;
  - stato: "Strati: N, nascosti: X splat (a + b), LaMa: K ritagli, Y s" + tempi delle fasi; interruttore "Evidenzia riempimento" (magenta, resta nella scena salvata).
- Prova numpy `tools/fill_behind_test.py` (parete inclinata 3 m, scatola 1 m, cilindro 2 m), maxTravel 0,5: pixel vuoti 0,05% (v12: 8,6%); errore parete dietro la scatola 2,7% sullo strato più profondo. Limite: lo strato 1 prolunga dietro l'oggetto la superficie del bordo più vicino (es. il cilindro), la parete giusta arriva con lo strato 2. A 1 m l'errore sale al 5,6%.
- **v14 (da provare)**: Moebius (diffusione, 0,22 B, MLX sulla GPU) al posto di LaMa sui ritagli più grandi, per confrontare i due metodi sulla stessa foto.
  - Impostazioni: "Riempimento" LaMa/Moebius (predefinito Moebius), "Ritagli Moebius" 1/2/4/8 (predefinito 4, i più grandi; gli altri a LaMa; ritagli vicini accorpati entro il 5% del lato), "Profondità del riempimento" liscia (v13)/stimata (predefinito stimata), sezione "Modello Moebius" con variante `ft_places2` (q4-ff-spatial-vae, 322 MB) o `pretrained` (q4, 590 MB), download con ripresa in Application Support/Moebius.
  - Moebius: 8 passi, guidance 2, seme 0, pasteBack, guida in serie (`MOEBIUS_MLX_SERIAL_CFG=1`, picco ~2 GB). Prima di Moebius si liberano Depth Anything e LaMa; Moebius si libera alla fine della foto. Se la memoria libera (`os_proc_available_memory`) è sotto 2,6 GB (pretrained 3,2 GB) o un ritaglio fallisce, quel ritaglio va a LaMa e il motivo è nello stato.
  - Profondità stimata: Depth Anything sull'immagine composta; per zona scala e offset in disparità (minimi quadrati, 3 giri con scarto a 2,5 × MAD) sullo sfondo noto attorno (2% del lato); se lo sfondo attorno ha poca escursione (p90−p10 < 25%) scala globale e solo offset; < 40 punti o residuo > 8% → push-pull; ≥ 1,08 × primo piano; bordo = push-pull, sfumatura su 5 px.
  - Prova numpy `tools/fill_depth_align_test.py` (scena della v13 + oggetto nascosto a 2,2 m dietro la scatola): errore sull'oggetto 4,3% (liscia 21,6%), mediano 1,4%, gradino sul bordo 0,14% → OK. Con maxTravel 0,25 l'errore medio sale al 6,1% (zona più stretta). Moebius in Python non eseguito: formato d'ingresso preso dal README e dal sorgente di Moebius-MLX.
  - Stato: "Riempimento: Moebius K ritagli (+ LaMa J), passi N, Y s (Moebius a/b s a ritaglio, caricamento c s, memoria di picco M MB); profondità: stimata in X zone su Z, t s" + note.
- **Da provare sul telefono (v14)**: scaricare il modello; Interno, "Quanto ti muovi" 50 cm; stessa foto (persona o oggetto vicino davanti a uno sfondo con oggetti) con LaMa e con Moebius, profondità liscia e stimata; nel visore spostarsi di lato di 30–50 cm. Chiedere il messaggio di stato (tempi, memoria, note) e quale combinazione è migliore; se l'app si chiude con Moebius, provare "Ritagli Moebius" 1.
- **Da provare sul telefono (v13)**: Interno, "Quanto ti muovi" 50 cm, "Evidenzia riempimento" attivo; foto di una persona o di un oggetto vicino; nel visore spostarsi di lato di 30–50 cm. Chiedere il messaggio di stato (strati, ritagli LaMa, tempi) e se restano buchi neri o aloni.
- Ancora fuori: buchi ai bordi dell'inquadratura ("Espandi il mondo").

### 4. Import PLY di Scaniverse: "Header start missing"
- `PLYReader` vuole l'intestazione esattamente "ply\n"; serve il file dell'utente per vedere com'è (forse "\r\n" o un formato diverso).
- **v12 (da provare)**: `PLYReader` accetta BOM e "\r\n"; `SplatImporter` riconosce il formato dai primi byte (gzip/"NGSP" = SPZ anche se si chiama .ply; ZIP = messaggio chiaro). Se l'errore resta, serve comunque il file.

## Arretrato

- Rifinitura/addestramento sul telefono (Brush o msplat).
- "Espandi il mondo" (servizio cloud con licenza commerciale), da fare per ultimo.
- Esportazione delle scene in PLY; cattura senza LiDAR; elaborazione in background.
- Preparazione alla vendita: account sviluppatore a pagamento, togliere SHARP, privacy.
- Idee non ancora scelte: blocco esposizione/bilanciamento del bianco in cattura, ingrandimento guidato dai contorni, gaussiane orientate lungo le superfici, Depth Anything a riquadri.
