# Revive

**Restauration IA de photos et vidéos anciennes** — netteté, visages, couleur,
fluidité. 100 % local, sur un GPU grand public (4 Go de VRAM).

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5C3EE8?logo=opencv&logoColor=white)
![Licence](https://img.shields.io/badge/licence-MIT-green)

![Avant / après — portrait de Daguerre, 1844](docs/media/demo_photo.jpg)

*À gauche l'original (1844), à droite la sortie Revive : upscale ×2 + restauration
du visage (CodeFormer).*

---

## Ce que fait Revive

- **Netteté** — super-résolution ×2 ou ×4 (Real-ESRGAN) avec tuilage automatique.
- **Visages** — détection YuNet, alignement FFHQ 512, restauration **CodeFormer**
  à poids de fidélité réglable (rides, pores et identité préservés), recollage à
  bord doux.
- **Couleur** — colorisation des photos et vidéos N&B (**DDColor** large), avec
  un **pinceau d'indices** pour corriger un objet que le modèle s'est trompé à
  colorier.
- **Fluidité** — interpolation 30 → 60 fps (Practical-RIFE).
- **Vidéo** — stabilisation temporelle par flux optique (−48 % de scintillement),
  audio d'origine conservé, H.264.
- **Comparateur** — après chaque traitement, une page HTML **autonome** avec un
  curseur avant/après s'ouvre dans le navigateur.

## Aperçu

**Colorisation d'une photo d'archive (1936)**

![Colorisation — Migrant Mother, Dorothea Lange, 1936](docs/media/demo_color.jpg)

**Le pinceau de couleur : un point, une couleur, le panneau devient rouge**

![Sans indice / avec indice rouge / référence](docs/media/demo_hint.jpg)

*Gauche : l'entrée N&B. Milieu : colorisation DDColor (panneau violet, faux).
Droite : un seul indice `422,190,red` — panneau rouge, lettres restées blanches.*

**De vraies photos historiques dégradées** (domaine public, `docs/media/`)

| | |
|---|---|
| ![Boulevard du Temple, 1838](docs/media/demo_old_boulevard_1838.jpg) | ![The Horse in Motion, 1878](docs/media/demo_old_horse_1878.jpg) |
| Louis Daguerre, *Boulevard du Temple*, 1838 | Eadweard Muybridge, *The Horse in Motion*, 1878 |

## Installation

Prérequis : Python 3.12+ (testé 3.14), `ffmpeg`, GPU NVIDIA conseillé (le CPU
fonctionne, plus lentement).

```bash
git clone https://github.com/THEGENTLEMAN31/revive.git
cd revive
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python scripts/fetch_models.py     # ~1,3 Go, SHA-256 vérifié
```

Le modèle de détection YuNet est inclus dans `assets/`. Les poids sont
téléchargés dans `models/` (ignoré par git) ; `--all` ajoute GFPGAN et DDColor
tiny (replis optionnels). Voir [`docs/media/CREDITS.md`](docs/media/CREDITS.md) pour
les licences.

## Utilisation

```bash
# photo : upscale ×2, visages restaurés + comparateur HTML à côté
./.venv/bin/python -m revive.cli photo docs/media/daguerre_portrait.jpg --out out/daguerre.png

# photo rapide : ×4 avec realesr-general (~4× plus rapide)
./.venv/bin/python -m revive.cli photo src.jpg --out out/photo.png --scale 4 --fast

# coloriser une photo N&B
./.venv/bin/python -m revive.cli photo docs/media/migrant_mother.jpg --out out/color.png --colorize

# corriger la couleur d'une zone (pinceau) : x,y,couleur
./.venv/bin/python -m revive.cli photo panneau.png --out out/stop.png --colorize --hint 422,190,red

# vidéo : upscale ×2, visages, stabilisation, audio conservé
./.venv/bin/python -m revive.cli video clip.mp4 --out out/clip.mp4

# vidéo + 60 fps (source ~30 fps)
./.venv/bin/python -m revive.cli video clip.mp4 --out out/clip60.mp4 --fast --fps 60

# régler ou couper la restauration de visage
./.venv/bin/python -m revive.cli photo old.jpg --out out/x.png --no-face
./.venv/bin/python -m revive.cli photo old.jpg --out out/x.png --face-strength 0.6 --fidelity 0.9

# banc d'essai reproductible
./.venv/bin/python -m revive.cli bench
```

**Options principales**

| Option | Effet |
|---|---|
| `--scale {2,4}` | facteur d'upscale (défaut 2) |
| `--fast` | upscale ×4 `realesr-general` (40 ms) au lieu de `x2plus` (157 ms) |
| `--colorize` | colorise si l'image est en niveaux de gris |
| `--hint X,Y,COULEUR` | indice de couleur répétable (`#RRGGBB` ou nom : `red`, `rouge`…) |
| `--face-model {codeformer,gfpgan}` | moteur visage (défaut `codeformer`) |
| `--fidelity F` | CodeFormer : 0 = plus beau, 1 = plus fidèle (défaut 0,8) |
| `--face-strength F` | dosage du collage visage (défaut 0,6) |
| `--face-detail F` | réinjection rides/pores du crop d'origine (défaut 0,8) |
| `--no-face` | ne pas toucher aux visages |
| `--fps N` | double la cadence vidéo (`60` pour une source 30) |
| `--max-frames N` | limiter le nombre de frames vidéo |
| `--no-html` | ne pas générer le comparateur |
| `--device {auto,cuda,cpu}` | périphérique |

La sortie est un fichier (PNG pour les photos, MP4 H.264 pour les vidéos) et un
`<nom>.html` de comparaison.

## Comment ça marche

```
photo / vidéo
   └─► [colorisation DDColor + indices si N&B] ─► upscale Real-ESRGAN (tuiles)
       └─► YuNet → alignement FFHQ 512 → CodeFormer → recollage masque doux
           └─► vidéo : stabilisation flux optique ─► [RIFE 60 fps] ─► H.264 + audio
```

| Modèle | Rôle | Taille | Temps (3050) | Licence |
|---|---|---|---|---|
| RealESRGAN_x2plus | upscale ×2 | 64 Mo | 157 ms (256→512) | BSD-3 |
| realesr-general-x4v3 | upscale ×4 | 4,7 Mo | 40 ms (256→1024) | BSD-3 |
| CodeFormer | visage | 360 Mo | 210 ms / 512² | S-Lab 1.0 (non commercial) |
| GFPGAN v1.4 | visage (option) | 333 Mo | 112 ms / 512² | Apache-2.0 |
| DDColor large | colorisation | 870 Mo | 260 ms / 512² | Apache-2.0 |
| Practical-RIFE | interpolation | 24 Mo | 15 ms / 512² | MIT |
| YuNet | détection visage | 232 Ko | 6 ms | MIT |

- **CodeFormer** plutôt que GFPGAN : la NTIRE 2025 mesure la qualité *et*
  l'identité ; CodeFormer la préserve mieux (IDS 0,60 vs 0,42) et son poids de
  fidélité garde rides et pores. `--face-detail` réinjecte les hautes fréquences
  du crop d'origine pour éviter l'effet « peau lisse ».
- **Indices de couleur** : la zone est la composante connexe du point dans
  l'image « sans contours » (Canny 50/150 + remplissage des trous), pondérée par
  la luminance pour laisser intactes les lettres blanches ; seuls les canaux a/b
  de cette zone sont remplacés par la couleur demandée.
- **Vidéo** : stabilisation par flux optique dense (Farneback) avec poids
  `β·exp(−diff/22)` — on mélange là où les frames coïncident, pas dans les
  occlusions. Audio remuxé en AAC, vidéo H.264 `+faststart`.
- Les architectures `basicsr`/`gfpgan`/`codeformer` sont **vendorisées** dans
  `revive/vendor/` (elles ne s'installent pas sur Python 3.14) avec des
  équivalents torch pur pour les opérations CUDA de StyleGAN2.

## Résultats mesurés

Banc synthétique (`revive bench`, RTX 3050, dégradation contrôlée ×2/×4) :

| Image | Modèle | PSNR bicubique → Revive | SSIM bicubique → Revive | LPIPS bicubique → Revive |
|---|---|---|---|---|
| kalpana | x2plus | 26,7 → **27,9** | 0,79 → **0,82** | 0,44 → **0,17** |
| laurel | x2plus | 28,9 → **29,3** | 0,83 → **0,84** | 0,36 → **0,14** |
| kalpana | x4v3 | 23,7 → **24,8** | 0,73 → **0,76** | 0,62 → **0,37** |
| laurel | x4v3 | 25,4 → **26,8** | 0,77 → **0,81** | 0,53 → **0,30** |

**Par type de dégradation** (`scripts/bench_degradations.py`, LPIPS) :

| Dégradation | Dégradé → Revive | Verdict |
|---|---|---|
| bruit gaussien σ=18 | 0,498 → **0,086** | spectaculaire |
| flou gaussien σ=2,5 | 0,351 → **0,129** | très net |
| JPEG q=8 | 0,337 → **0,215** | net |
| basse résolution ×4 | 0,270 → **0,217** | perceptuel (PSNR baisse un peu) |
| rayures + poussière | 0,473 → 0,470 | **non traité** |
| délavé (contraste écrasé) | 0,164 → 0,208 | **non traité** |

**Autres chiffres**

- stabilité temporelle vidéo (scène fixe, bruit indépendant par frame, 8 frames) :
  **−48 %** d'erreur temporelle avec la stabilisation ;
- colorisation : ΔE chroma **19,5–22,4**, colorfulness 53–71 ; drapeau US, rose,
  Tour Eiffel, paella : corrects ; panneau STOP : violet → corrigé par indice ;
- visage (CodeFormer, fidélité 0,8, collage 0,6, détail 0,8) :
  LPIPS 0,418 → **0,401**, PSNR et SSIM stables.

Protocole complet, décisions et écarts : [`TECHNICAL.md`](TECHNICAL.md).

## Tests

```bash
./.venv/bin/python -m pytest                     # 49 tests
./.venv/bin/python scripts/bench_degradations.py # banc par dégradation
```

## Structure

```
revive/                code (models, faces, hints, temporal, pipeline, bench, cli)
  vendor/              architectures tierces (ESRGAN, GFPGAN, CodeFormer, DDColor, RIFE)
scripts/               fetch_models.py, bench.py, bench_degradations.py
tests/                 49 tests
docs/media/            médias réels (domaine public), démos, crédits
SPEC.md                contrat du projet et cibles
TECHNICAL.md           décisions et mesures
```

## Limites connues

- **Rayures, poussière et photos délavées** ne sont pas réparées (il faudrait un
  modèle d'inpainting et une correction de tons dédiée).
- La colorisation et la restauration de visage **inventent** des détails ;
  `--face-strength`, `--fidelity`, `--no-face` et `--hint` permettent de doser.
- La colorisation se trompe sur des objets hors distribution (orchidée, panneau
  STOP) : le pinceau d'indices est là pour ça.
- L'interpolation ne gère que le doublement de cadence (30 → 60).
- Traitement hors ligne : ~0,26 s/frame de colorisation en 512², pas du temps réel.
- Testé sur RTX 3050 Laptop 4 Go, Python 3.14, torch 2.14.0, OpenCV 5.0.0.

## Médias et licences

Photos et vidéos de démonstration : domaine public (NASA, Maison-Blanche,
Wikimedia, archives historiques) — sources et licences dans
[`docs/media/CREDITS.md`](docs/media/CREDITS.md). Le code est sous licence MIT ;
les modèles appartiennent à leurs auteurs (voir le tableau ci-dessus).
