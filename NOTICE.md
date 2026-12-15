# Componenti di terze parti

## MetalSplatter
Copyright (c) 2026 Sean Cier — Licenza MIT (vedi `MetalSplatter/LICENSE`).
Fork locale in `MetalSplatter/`, con le modifiche descritte in `MetalSplatter-PATCH.diff`.
v15: modificati anche lo shader (`SplatProcessing.metal`, `ShaderCommon.h`: nebbia a distanza e taglio degli splat lontani), `SplatRenderer.swift` (parametri della nebbia) e `EncodedSplatPoint.swift` (lettura dei campi); ogni modifica è marcata `[SplatVisore]`. v16: strati per chunk (`SplatChunk.layerFlags`, `ChunkInfo.layerFlags`: strato lontano con la sola rotazione della vista, nebbia a distanza solo sugli splat generati). Restano sotto licenza MIT.

## Google Cardboard SDK
Copyright 2019–2021 Google LLC — Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0).
`SplatVisore/Rendering/CardboardLens.swift` e `Distortion.metal` sono un porting in Swift/Metal di:
`sdk/lens_distortion.cc`, `sdk/polynomial_radial_distortion.cc`, `sdk/distortion_mesh.cc`,
`sdk/sensors/neck_model.cc`, `sdk/rendering/ios/metal_distortion_renderer.mm`,
parametri da `sdk/qrcode/cardboard_v1/cardboard_v1.h` e `sdk/qrcode/ios/sdk.bundle/resolutions.csv`.
Modifiche: traduzione in Swift, texture array a due strati al posto di due texture.

## Depth Anything V2 Small — incluso
Modello di Lihe Yang et al., conversione Core ML di Apple (apple/coreml-depth-anything-v2-small),
Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0). Scaricato durante la build
in `SplatVisore/Models/DepthAnythingV2SmallF16.mlpackage`, senza modifiche.

## LaMa — incluso
Resolution-robust Large Mask Inpainting with Fourier Convolutions (Suvorov et al., advimman/lama),
Apache License 2.0. Conversione Core ML Dadm-n/lama-dilated-coreml (palettizzata a 6 bit),
scaricata durante la build in `SplatVisore/Models/LaMa.mlpackage`, senza modifiche.

## Moebius — non incluso, scaricato dall'app
"Moebius" (hustvl/Moebius, ECCV 2026), inpainting a diffusione da 0,22 B parametri,
Apache License 2.0. Pesi convertiti in MLX da iky1e su Hugging Face, scaricati dall'app
(commit fissati in `MoebiusInpainter.swift`), senza modifiche:
- `iky1e/moebius-ft-places2-mlx-q4-ff-spatial-vae` (variante `ft_places2`, ~322 MB);
- `iky1e/moebius-pretrained-mlx-q4` (variante `pretrained`, ~590 MB).
Attenzione: `ft_places2` è rifinito su Places2, dataset concesso solo per ricerca e usi non
commerciali; per la versione in vendita va verificato o va usata la variante `pretrained`.
Il VAE è quello di Stable Diffusion XL (stabilityai/sdxl-vae, licenza MIT), distribuito con
PixelHacker (hustvl/PixelHacker, Apache 2.0) e incluso nei pacchetti MLX.
Il README di Moebius dichiara codice e pesi Apache 2.0 con uso commerciale consentito.

## Moebius-MLX — incluso (libreria)
Copyright Kyle Howells — doppia licenza Apache 2.0 / MIT (kylehowells/Moebius-MLX).
Dipendenze: mlx-swift (Apple, MIT), swift-transformers e swift-huggingface (Hugging Face,
Apache 2.0) e loro dipendenze (swift-crypto, swift-nio, swift-collections ecc., Apache 2.0;
yyjson, MIT; EventSource, MIT).

## Riempimento dietro gli oggetti — solo l'idea
Lo schema a strati di `DepthSplats.fillLayer` segue l'idea dell'articolo "3D Photography using
Context-aware Layered Depth Inpainting" (Shih et al., CVPR 2020), reimplementata da zero.
Nessun codice né peso dal loro repository (MIT, ma include EdgeConnect, CC BY-NC 4.0: non commerciale).

## SHARP (Apple) — non incluso
Il modello va scaricato a parte. Licenza Apple Machine Learning Research Model: solo ricerca,
uso commerciale escluso. Conversione Core ML: pearsonkyle/Sharp-coreml.
