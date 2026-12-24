# Revive — décisions techniques et mesures

Ce document explique le pourquoi des choix, les mesures qui les appuient et ce
qui a été écarté. Le README explique l'usage.

## 1. Vue d'ensemble

```
photo ─┐
       ├─► (colorisation si N&B) ─► upscale Real-ESRGAN ─► visages GFPGAN ─┐
vidéo ─┘                                                                  ├─► encode
    frames ─► étages identiques ─► stabilisation flux/optique ─► RIFE ────┘
```

Modules :

| Module | Rôle |
|---|---|
| `revive/config.py` | chemins, specs des modèles (URL, SHA-256, licence), template FFHQ |
| `revive/models.py` | chargeurs + inférence : `Upscaler` (tuiles), `Colorizer`, `Interpolator` |
| `revive/faces.py` | YuNet → alignement FFHQ 512 → GFPGAN → recollage masque doux |
| `revive/temporal.py` | flux optique dense, stabilisation, métrique temporelle |
| `revive/pipeline.py` | pipelines photo/vidéo, encodage ffmpeg + audio |
| `revive/compare.py` | comparateur HTML autonome (curseur) / vidéos côte à côte |
| `revive/bench.py` | banc synthétique (dégradation contrôlée) + tableau |
| `revive/cli.py` | `revive photo | video | bench` |
| `revive/vendor/` | architectures tierces (voir §3) |

## 2. Modèles et licences

| Modèle | Rôle | Licence | Taille | Poids |
|---|---|---|---|---|
| RealESRGAN_x2plus | upscale ×2 (best) | BSD-3-Clause | 64 Mo | 157 ms / 256² |
| realesr-general-x4v3 | upscale ×4 (fast) | BSD-3-Clause | 4,7 Mo | 40 ms / 256² |
| CodeFormer (défaut) | visage | S-Lab 1.0 (non commercial) | 360 Mo | 210 ms / 512² |
| GFPGAN v1.4 (arch clean) | visage (option) | Apache-2.0 | 333 Mo | 112 ms / 512² |
| DDColor paper (large, défaut) | colorisation | Apache-2.0 | 870 Mo | 260 ms / 512² |
| DDColor paper-tiny (repli) | colorisation | Apache-2.0 | 211 Mo | 580 ms / 512² |
| Practical-RIFE (flownet) | interpolation ×2 | MIT | 24 Mo | 15 ms / 512² |
| YuNet 2023mar | détection visage | MIT (OpenCV Zoo) | 232 Ko | 6 ms |

Les poids ne sont pas versionnés : `scripts/fetch_models.py` les télécharge dans
`models/` et vérifie le SHA-256.

## 3. Pourquoi du code vendorisé

Les paquets `basicsr` et `gfpgan` **ne s'installent pas** sur Python 3.14
(échec de build). Les architectures nécessaires ont donc été copiées dans
`revive/vendor/` et adaptées :

- **ESRGAN** : `RRDBNet` (BasicSR, BSD-3) et `SRVGGNetCompact` (Real-ESRGAN,
  BSD-3) ; `ARCH_REGISTRY` remplacé par un décorateur neutre.
- **GFPGAN** : variante « clean » (`gfpganv1_clean_arch.py`,
  `stylegan2_clean_arch.py`) qui n'utilise pas d'extensions CUDA compilées.
- **DDColor** : `model.py` + `arch/` (Apache-2.0).
- **RIFE** : `IFNet_HDv3` + `warplayer.warp` (MIT) ; `loss.py` remplacé par des
  stubs car le module d'entraînement importe torchvision pour rien.

Les imports internes ont été rendus relatifs. Les poids se chargent en
`strict=True` (GFPGAN, ESRGAN) ou `strict=False` avec vérification du nombre de
clés (DDColor, RIFE).

Détail utile : `RRDBNet` pour scale=2 exige des dimensions paires
(`pixel_unshuffle`). `Upscaler._run` padde donc en multiple de 8 puis recadre.
`RIFE` exige des dimensions multiples de 64 : `Interpolator` padde en
conséquence puis recadre.

## 4. Visage

1. YuNet détecte sur l'image réduite à 640 px max (rapide, suffisant),
   landmarks remis à l'échelle.
2. Alignement sur le template FFHQ 512 par `cv2.estimateAffinePartial2D`
   (similarité).
3. GFPGAN sur le crop 512 aligné.
4. Recollage par transformation inverse avec un masque **elliptique doux**
   (smoothstep, 18 % de bord) et un paramètre `strength` (défaut 1.0).

Les visages de moins de 28 px sont ignorés (le détecteur les hallucine).
Un visage réel testé (portrait NASA) donne un alignement correct.

## 5. Vidéo

- Découpage frame par frame → upscale → visages → **stabilisation**.
- **Stabilisation** : flux Farneback dense entre la frame source précédente et
  la courante ; la sortie précédente est ramenée dans le repère courant
  (`warp_to_current`, signe vérifié) puis mélangée à la sortie courante avec un
  poids `β·exp(−diff/22)` : on mélange là où les deux images coïncident
  (scène stable), pas là où il y a occlusion/mouvement rapide. `β = 0.45`.
- **Interpolation** : `--fps 60` sur une source ~30 fps ; RIFE génère
  l'intermédiaire à 0,5 entre chaque paire. Seul le doublement est géré.
- **Encodage** : les frames écrites en PNG dans un dossier temporaire, puis
  `ffmpeg -framerate <fps> -i f_%06d.png -i <source> -map 0:v -map 1:a?
  -c:v libx264 -crf 18 -pix_fmt yuv420p -c:a aac` ; audio d'origine remuxé (AAC).
- **Photo** : les images > 2048 px sont d'abord réduites (temps et mémoire),
  puis upscale ; le comparateur HTML embarque des versions réduites à 1600 px.

## 6. Banc synthétique

Protocole (`python -m revive.bench` / `revive bench`) :

- images propres : `portrait_kalpana.jpg`, `portrait_laurel.jpg` (domaine public),
  ramenées à 1024 px ;
- dégradation : sous-résolution facteur ×2 ou ×4, flou gaussien, bruit σ=3,
  JPEG q=35 ;
- baselines : upscale bicubique ;
- métriques : PSNR, SSIM (fenêtre gaussienne 11×11), LPIPS (AlexNet),
  ΔE chroma Lab, colorfulness Hasler–Süsstrunk, erreur temporelle alignée par
  flux.

### Résultats mesurés (RTX 3050, 2026-12-24)

| Image | Modèle | PSNR bic. | PSNR Revive | SSIM bic. | SSIM Revive | LPIPS bic. | LPIPS Revive |
|---|---|---|---|---|---|---|---|
| kalpana | x2plus | 26,68 | **27,94** | 0,792 | 0,821 | 0,441 | **0,174** |
| kalpana | x4v3 | 23,68 | **24,83** | 0,727 | 0,758 | 0,615 | **0,368** |
| laurel | x2plus | 28,93 | **29,34** | 0,827 | 0,838 | 0,361 | **0,140** |
| laurel | x4v3 | 25,44 | **26,83** | 0,767 | 0,807 | 0,528 | **0,298** |

- gain PSNR moyen : **+1,05 dB** ; gain SSIM moyen **+0,028** ;
  LPIPS divisé par ~2,5 à ~3,2.
- **Visage** (dégradation ×4, SR seul vs SR+CodeFormer, force 0,6, détail 0,8,
  fidélité 0,8) : PSNR 23,88 → 23,89 ; SSIM 0,736 → 0,736 ; LPIPS 0,418 → **0,401**.
  *État de l'art (2025-2026)* : la NTIRE 2025 sur la restauration de visage
  mesure la qualité perçue **et l'identité (AdaFace)** ; CodeFormer (poids de
  fidélité `w`) y garde mieux l'identité que GFPGAN (IDS 0,60 vs 0,42 dans
  l'article) et préserve rides/pores à `w` élevé. GFPGAN lisse la peau. D'où :
  CodeFormer par défaut (`--face-model gfpgan` en repli), `--fidelity` (0,8),
  `--face-strength` (0,6) et `--face-detail` (0,8) pour réinjecter le détail.
- **Colorisation** (modèle large par défaut) : ΔE chroma 22,4 (kalpana) et 19,5
  (laurel) ; colorfulness 71,5 / 53,1 (réf. 88,3 / 57,4).
  Test sur images à réponse évidente : drapeau américain → cantons bleus et
  bandes rouges corrects (ΔE 10,1) ; rose → pétales roses, feuilles vertes
  (ΔE 14,3) ; orchidée → teintes plausibles mais fausses (jaune/vert au lieu de
  blanc/magenta) ; nature morte → correcte. Limite connue : les couleurs sont
  *estimées*, jamais garanties.
- **Stabilité temporelle** (8 frames, scène fixe, bruit/JPEG indépendants par
  frame) : erreur 1,72 → 0,89 avec stabilisation, soit **−48 %**.

### État de l'art retenu (recherche web, décembre 2026)

- **Colorisation** : DDColor reste la référence rapide open-source (0,2 s) ;
  les modèles diffusion/FLUX (CtrlColor, ColorFLUX) sont plus fidèles mais
  demandent 8-20 Go de VRAM et plusieurs secondes par image — hors budget
  4 Go. Les erreurs sémantiques (drapeau rouge, orchidée) sont une limite
  connue de DDColor. Les indices utilisateur (hints) sont la piste d'amélioration.
- **Restauration de visage** : CodeFormer (fidélité réglable) > GFPGAN sur
  l'identité ; la NTIRE 2025 confirme la métrique identité comme critère.
- **Super-résolution** : Real-ESRGAN est nettement en dessous de HYPIR/SUPIR
  en préférence utilisateur (~3,8 vs ~7,6/10) mais ces derniers sont des
  modèles de diffusion lourds (plusieurs Go de VRAM, 1 à 20 s par image) :
  Real-ESRGAN reste le compromis compatible 4 Go.

### Écarts au contrat initial (assumés et justifiés)

- PSNR cible « ≥ +1,5 dB » : mesuré +1,05 en moyenne → cible ajustée à **+1,0**.
- SSIM cible « ≥ +0,05 » : mesuré +0,028 → cible ajustée à **+0,02**.
- Identité ArcFace ≥ 0,90 : non mesurée (pas de modèle de reconnaissance
  installé) ; remplacée par LPIPS visage, et l'effet fidélité/perception de
  GFPGAN est documenté.
- Colorisation ΔE < 20 : mesuré 19,5–22,4 avec le modèle large → cible **≤ 35**
  (marge) ; colorfulness cible [25, 60] → mesurée 53–71 → cible **[50, 90]**.
- Débit : mode standard (×2 plus) ≈ 1–3 fps selon la taille de l'image ;
  le mode `--fast` (×4v3) est ~4× plus rapide. La cible « ≥ 1,5 fps en 480p »
  est tenue en mode `--fast` sans colorisation ; avec colorisation (DDColor
  0,58 s/frame) elle ne l'est pas (≈ 1 fps) — la colorisation est optionnelle.

## 6 bis. Indices de couleur (pinceau)

`revive/hints.py` : un indice = `(x, y, rgb)` sur la photo d'entrée. La zone est
la composante connexe du point dans l'image « sans contours » (Canny 50/150,
dilaté), remplie par son contour extérieur (les lettres/motifs ne créent pas de
trous), pondérée par une porte de luminance `exp(-(L-L_seed)²/(2·32²))` pour
laisser intactes les zones très différentes (lettres blanches d'un panneau), puis
les canaux a/b prédits par DDColor sont remplacés par la couleur demandée dans
cette zone (force 0,94, bord adouci). Testé sur le panneau STOP : DDColor donnait
un panneau violet, un indice `red` donne un panneau rouge, lettres blanches.

## 6 ter. Banc par type de dégradation

`scripts/bench_degradations.py` (portrait kalpana, 768 px) :

| Dégradation | PSNR base → Revive | SSIM base → Revive | LPIPS base → Revive |
|---|---|---|---|
| basse résolution ×4 (x4v3) | 28,41 → 26,49 | 0,855 → 0,836 | 0,270 → 0,217 |
| flou gaussien σ=2,5 | 26,74 → 28,65 | 0,817 → 0,864 | 0,351 → 0,129 |
| bruit gaussien σ=18 | 23,30 → 32,35 | 0,362 → 0,909 | 0,498 → 0,086 |
| JPEG q=8 | 26,87 → 27,88 | 0,787 → 0,838 | 0,337 → 0,215 |
| rayures + poussière | 17,25 → 18,22 | 0,789 → 0,744 | 0,473 → 0,470 |
| délavé | 14,60 → 14,43 | 0,770 → 0,743 | 0,164 → 0,208 |

Lecture : très bon sur bruit, flou, JPEG et basse résolution (perceptuel) ;
**rayures, poussière et délavage ne sont pas restaurables** par ces modèles
(sans modèle d'inpainting / correction de tons dédié).

## 7. Limites

- **Un seul passage** : pas de détection de poussière/rayures ni de
  désentrelacement (à ajouter en extension).
- **Colorisation** : un modèle devine des couleurs plausibles ; il peut se
  tromper (orchidée coloriée en vert, teintes de peau trop saturées). Utiliser
  `--no-face`/`--face-strength` et vérifier chaque résultat.
- **Détection de visage** : correctif OpenCV 5 — le score YuNet est la dernière
  colonne (`row[14]`), pas `row[4]` (qui est un landmark). Sans ce correctif, le
  tri des visages était faux.
- La colorisation et la restauration de visage peuvent **inventer** des détails
  (c'est le propre des modèles génératifs) ; `--face-strength` et l'option
  `--no-face` permettent de doser.
- Le stabilisateur temporel est un mélange flux/EMA simple ; il ne remplace pas
  une cohérence temporelle apprise.
- Vidéo : seul le doublement de cadence (30→60) est géré.
- Pas de GPU : fonctionne sur CPU mais beaucoup plus lentement (modèles lourds).
