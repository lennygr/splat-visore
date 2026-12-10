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
- Rinomina l'IPA con la versione (ultima consegnata: **v14**, commit b49ef06) e mandalo in chat.
- L'utente installa con Sideloadly e Apple ID gratuito (firma valida 7 giorni).
- Nessun test locale possibile: verifica che compili guardando il log della Action (`gh run view --log-failed`). Se `gh` non è autenticato: gli errori di compilazione compaiono come annotazioni, leggibili senza login da `https://api.github.com/repos/lennygr/splat-visore/check-runs/<job_id>/annotations` (job id da `.../actions/runs/<run_id>/jobs`). Per la logica numerica usa script Python/numpy di prova.

## Architettura

| Cartella | Contenuto |
|---|---|
| `App/` | `AppModel` (pipeline: foto → profondità → splat; import; cattura), `ContentView` (menu), `VRView` (visore, gesti, pizzico) |
| `Reconstruction/` | `FillModels` (v14: chi riempie cosa, LaMa/Moebius/Depth Anything in memoria, diagnostica), `MoebiusInpainter` (Moebius via MoebiusMLX, varianti, `MoebiusDownloader`), `DepthModel` (Depth Anything V2 Small, ingresso fisso 518×392: le foto verticali vengono ruotate e poi `rotateBack`), `DepthSplats` (mappa di profondità → gaussiane; strati nascosti dietro i bordi con `fillLayer`), `StereoDepth` (scala metrica da foto spaziali con flusso ottico Vision), `Inpainter` (protocollo `CropInpainter` con ritagli comuni + `LaMaInpainter` 512×512), `SplatImporter` (PLY/SPZ/.splat), `SharpModel` (SHARP, solo ricerca) |
| `Capture/` | `CaptureView` (cattura guidata ARKit+LiDAR con 36 pallini), `SceneFusion` (fusione degli scatti in un'unica nuvola di splat, griglia di voxel anti-doppioni) |
| `Rendering/` | `StereoRenderer` (due occhi, MetalSplatter, amplificazione dei vertici), `CardboardLens` (porting del Cardboard SDK: FOV, mesh di distorsione, modello del collo), `Distortion.metal` |
| `Tracking/` | `HeadTracking` (ARKit 6DoF con ricaduta su CoreMotion, `WalkingTracker`), `PinchDetector` (Vision hand pose) |
| `MetalSplatter/` | fork di MetalSplatter con SplatIO/PLYIO |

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
