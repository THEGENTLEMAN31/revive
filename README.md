# Revive

**Restauration IA de photos et vidéos anciennes** — upscale, visages, couleur,
fluidité. Traitement local sur GPU grand public (4 Go de VRAM).

![Avant / après — portrait de Daguerre, 1844](docs/media/demo_photo.jpg)

*À gauche l'original (1844), à droite la sortie Revive : upscale ×2 + restauration
du visage.*

![Colorisation — Migrant Mother, Dorothea Lange, 1936](docs/media/demo_color.jpg)

*Colorisation optionnelle (`--colorize`) d'une photo d'archive en noir et blanc.*

## Ce que ça fait

- **Netteté** : super-résolution ×2 ou ×4 (Real-ESRGAN), avec tuilage automatique.
- **Visages** : détection YuNet, alignement FFHQ, restauration GFPGAN des
  visages détectés, recollage à bord doux.
- **Couleur** (option) : colorisation des photos/vidéos en noir et blanc (DDColor).
- **Fluidité** (option) : interpolation 30 → 60 fps (Practical-RIFE).
- **Vidéo** : audio d'origine conservé (H.264 + AAC), stabilisation temporelle
  par flux optique pour atténuer le scintillement.
- **Comparateur** : après chaque traitement, une page HTML autonome avec un
  curseur avant/après s'ouvre dans le navigateur.

## Installation

Prérequis : Python 3.12+ (testé 3.14), `ffmpeg`, GPU NVIDIA conseillé (le CPU
marche, plus lentement).

```bash
git clone https://github.com/THEGENTLEMAN31/revive.git
cd revive
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python scripts/fetch_models.py     # ~660 Mo, SHA-256 vérifié
```

## Utilisation

```bash
# photo : upscale ×2, visages restaurés, comparateur HTML à côté
./.venv/bin/python -m revive.cli photo docs/media/daguerre_portrait.jpg --out out/daguerre.png

# photo rapide ×4 (réalèsr-general, ~4× plus rapide que x2plus)
./.venv/bin/python -m revive.cli photo scr.jpg --out out/photo.png --scale 4 --fast

# coloriser une photo en noir et blanc
./.venv/bin/python -m revive.cli photo docs/media/migrant_mother.jpg --out out/color.png --colorize

# vidéo : upscale ×2, visages, stabilisation, audio conservé
./.venv/bin/python -m revive.cli video clip.mp4 --out out/clip.mp4

# vidéo : + interpolation 60 fps sur une source ~30 fps
./.venv/bin/python -m revive.cli video clip.mp4 --out out/clip60.mp4 --fast --fps 60

# ne pas restaurer les visages / doser leur force
./.venv/bin/python -m revive.cli photo old.jpg --out out/x.png --no-face
./.venv/bin/python -m revive.cli photo old.jpg --out out/x.png --face-strength 0.6

# banc d'essai reproductible
./.venv/bin/python -m revive.cli bench
```

Options communes : `--scale {2,4}`, `--fast`, `--colorize`, `--no-face`,
`--face-model {codeformer,gfpgan}`, `--face-strength F`, `--face-detail F`,
`--fidelity F`, `--hint X,Y,COULEUR`, `--device {auto,cuda,cpu}`, `--no-html`.
Vidéo : `--fps N`, `--max-frames N`.

La sortie est un fichier (PNG pour les photos, MP4 H.264 pour les vidéos) et un
`<nom>.html` de comparaison.

## Résultats mesurés

Banc synthétique (`revive bench`, RTX 3050, dégradation contrôlée ×2/×4) :

| Image | Modèle | PSNR bicubique → Revive | SSIM bicubique → Revive | LPIPS bicubique → Revive |
|---|---|---|---|---|
| kalpana | x2plus | 26,7 → **27,9** | 0,79 → **0,82** | 0,44 → **0,17** |
| laurel | x2plus | 28,9 → **29,3** | 0,83 → **0,84** | 0,36 → **0,14** |
| kalpana | x4v3 | 23,7 → **24,8** | 0,73 → **0,76** | 0,62 → **0,37** |
| laurel | x4v3 | 25,4 → **26,8** | 0,77 → **0,81** | 0,53 → **0,30** |

- stabilité temporelle (scène fixe, bruit indépendant par frame, 8 frames) :
  **−48 %** d'erreur temporelle avec la stabilisation flux optique ;
- colorisation (modèle large) : ΔE chroma 19,5–22,4, colorfulness 53–71 ;
- restauration de visage (CodeFormer, fidélité 0,8) : LPIPS 0,418 → 0,401,
  PSNR et SSIM stables ; `--face-detail` (défaut 0,8) réinjecte rides/pores du
  crop d'origine pour éviter l'effet peau lisse, `--face-strength` (défaut 0,6)
  dose le collage, `--fidelity` règle le compromis identité/qualité.

Détails, protocole et écarts assumés : [`TECHNICAL.md`](TECHNICAL.md).

## Indices de couleur (pinceau)

Quand DDColor se trompe (un panneau STOP violet, une orchidée verte), on lui
donne un indice : un point et une couleur. L'outil isole la zone entourée de
contours autour du point (baguette magique sur Canny + remplissage des trous),
garde les zones de luminance très différente (lettres blanches) et remplace les
canaux a/b prédits par la couleur demandée.

```bash
./.venv/bin/python -m revive.cli photo panneau_stop.png --out stop.png \
    --colorize --hint 422,190,red
```

![Sans indice / avec indice rouge / référence](docs/media/demo_hint.jpg)

*À gauche l'entrée N&B, au milieu la colorisation DDColor (panneau violet),
à droite le résultat avec un seul indice `red` — lettres restées blanches.*

## Vraies photos d'archive

Tests sur des photographies historiques réellement dégradées (domaine public,
`docs/media/`) :

| Photo | Année | Traitement |
|---|---|---|
| `niepce_1827.jpg` | 1827 | upscale ×2, colorisation |
| `boulevard_1838.jpg` | 1838 | upscale ×2, colorisation |
| `horse_1878.jpg` | 1878 | upscale ×2, colorisation |

![Boulevard du Temple, 1838](docs/media/demo_old_boulevard_1838.jpg)

![The Horse in Motion, 1878](docs/media/demo_old_horse_1878.jpg)

Sur ces images, l'upscale nettoie le bruit et redonne des contours, la
colorisation reste prudente (souvent proche d'un virage sépia) et **les
rayures, taches et manques ne sont pas réparés** : c'est hors de portée d'un
modèle d'upscale/colorisation seul (il faudrait un modèle dédié inpainting).

### Types de dégradation (banc `scripts/bench_degradations.py`)

| Dégradation | LPIPS dégradé → Revive | Verdict |
|---|---|---|
| basse résolution ×4 | 0,270 → 0,217 | nette amélioration perceptuelle |
| flou gaussien | 0,351 → 0,129 | très nette |
| bruit gaussien | 0,498 → 0,086 | spectaculaire |
| JPEG q=8 | 0,337 → 0,215 | nette |
| rayures + poussière | 0,473 → 0,470 | **non traité** |
| délavé (contraste écrasé) | 0,164 → 0,208 | **non traité** |

## Comment ça marche

```
photo/vidéo
   └─► [colorisation DDColor si N&B] ─► upscale Real-ESRGAN (tuiles)
       └─► YuNet → alignement FFHQ 512 → GFPGAN → recollage masque doux
           └─► vidéo : stabilisation flux optique ─► [RIFE 60 fps] ─► H.264 + audio
```

- Les poids sont téléchargés et vérifiés (SHA-256) par `scripts/fetch_models.py` ;
  voir [`docs/CREDITS.md`](docs/CREDITS.md) pour les licences.
- Les architectures `basicsr`/`gfpgan`/`codeformer` sont vendorisées dans
  `revive/vendor/` (elles ne s'installent pas sur Python 3.14).
- Tests : `./.venv/bin/python -m pytest` (37 tests).

## Structure

```
revive/            code (models, faces, temporal, pipeline, bench, cli)
  vendor/          architectures tierces (licences dans docs/CREDITS.md)
scripts/           fetch_models.py
tests/             37 tests
docs/media/        médias réels (domaine public) + démos
SPEC.md            contrat du projet et cibles
TECHNICAL.md       décisions et mesures
```

## Limites connues

- Pas encore de détection de poussière/rayures ni de désentrelacement.
- Restauration de visage et colorisation **inventent** des détails ; à doser.
- L'interpolation ne gère que le doublement de cadence (30 → 60).
- La colorisation coûte ~0,58 s/frame en 512² : le pipeline reste utilisable
  hors ligne, pas en temps réel.
- Testé sur RTX 3050 Laptop 4 Go, Python 3.14, torch 2.14.0, OpenCV 5.0.0.
