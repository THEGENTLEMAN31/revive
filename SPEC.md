# SPEC — Revive

**Restauration IA de photos et vidéos anciennes** — upscale, visages, couleur, fluidité.

> Statut : **brouillon v0.1** (2026-12-24) — à valider ensemble avant la phase 0.
> Ce document est le contrat du projet : ce qui est « fini », ce qui est mesuré, ce
> qui est hors périmètre. Tout écart devra être justifié dans `TECHNICAL.md`.

---

## 1. Objectif

Revive est un outil **local** (GPU grand public, 4 Go de VRAM) qui prend une
photo ou une vidéo réelle abîmée — basse résolution, floue, bruitée, en noir et
blanc, saccadée — et produit une version restaurée :

- **netteté** : super-résolution ×2 / ×4 ;
- **visages** : restauration ciblée des visages détectés, sans changer la personne ;
- **couleur** : colorisation optionnelle des photos et vidéos en noir et blanc ;
- **fluidité** : interpolation 30 → 60 fps optionnelle ;
- **audio** conservé à l'identique pour les vidéos.

La sortie est un fichier propre (PNG/JPG ou MP4 H.264 + audio) et un
avant/après côte à côte. Aucune donnée ne quitte la machine.

## 2. Non-objectifs

- Pas de génération de contenu, pas de face swap, pas de « deepfake ».
- Pas de temps réel : traitement par lots (le mode webcam reste une extension
  hors contrat).
- Pas de course au SOTA : on n'entraîne aucun modèle, on assemble, on stabilise,
  on mesure.
- Pas de service cloud, pas d'application mobile.

## 3. Entrées / sorties

| Entrée | Formats | Limite |
|---|---|---|
| Photo | jpg, jpeg, png, tiff, webp, bmp | ≤ 4096 px de côté |
| Vidéo | mp4, mov, mkv, webm, avi | ≤ 1080p, ≤ 60 s par défaut |

| Sortie | Formats |
|---|---|
| Photo | PNG (défaut) ou JPG qualité 95 |
| Vidéo | MP4 H.264 (`yuv420p`, `+faststart`), **audio d'origine conservé** |
| Comparaison | image côte à côte / vidéo split, page HTML statique |

## 4. Pipeline

### Photo
1. Lecture + orientation EXIF.
2. Si l'image est en niveaux de gris et `--colorize` : colorisation (DDColor).
3. Upscale ×2 ou ×4 (Real-ESRGAN), par tuiles si nécessaire.
4. Détection des visages (YuNet, déjà éprouvé), restauration de chaque visage
   (GFPGAN), recollage avec masque à bord doux.
5. Écriture PNG/JPG + avant/après.

### Vidéo
1. Sondage ffprobe : résolution, fps, durée, pistes audio.
2. Extraction / décodage des frames (OpenCV + ffmpeg).
3. Pour chaque frame : upscale (tuiles), restauration des visages **suivis**
   (réutilisation de la détection + suivi), colorisation si demandée.
4. **Stabilisation temporelle** : la sortie d'une frame ne doit pas sauter par
   rapport à la précédente (warp par flux optique + mélange / masque de
   désocclusion pour la colorisation et les visages).
5. Interpolation 30 → 60 fps optionnelle (RIFE) avant encodage.
6. Encodage H.264 + remux de l'audio d'origine.

## 5. Modèles candidats

| Rôle | Modèle | Licence | Statut |
|---|---|---|---|
| Super-résolution | Real-ESRGAN (`RealESRGAN_x2plus`, `realesr-general-x4v3`) | BSD-3-Clause | retenu |
| Restauration visage | GFPGAN v1.4 | Apache-2.0 | retenu par défaut |
| Restauration visage | CodeFormer | S-Lab 1.0 (non commercial) | optionnel, non retenu par défaut |
| Colorisation | DDColor | Apache-2.0 | retenu |
| Colorisation | DeOldify | MIT | alternative, non retenu |
| Interpolation | Practical-RIFE | MIT | retenu |

Les poids ne sont pas versionnés dans le dépôt : téléchargés et vérifiés
(empreinte + licence) par `scripts/fetch_models.py` dans `models/` (ignoré par
git). Les licences et crédits sont reportés dans `docs/CREDITS.md`.

## 6. Métriques et cibles

Tout chiffre publié dans le README est la sortie de `scripts/bench.py`.
Les cibles sont relatives à une baseline (bicubique / traitement naïf) pour
rester valables malgré les versions de modèles.

### Qualité image (banc synthétique, dégradation ×2/×4)

Cibles verrouillées après les premières mesures (voir `TECHNICAL.md` §6) :

| Métrique | Baseline | Cible | Mesuré |
|---|---|---|---|
| PSNR (moyenne) | bicubique | ≥ +1,0 dB | +1,05 dB |
| SSIM (moyenne) | bicubique | ≥ +0,02 | +0,028 |
| LPIPS (AlexNet) | bicubique | ≥ −25 % (plus bas = mieux) | −55 à −62 % |
| Visage : LPIPS | SR seul | non dégradé | −6 % |
| Colorisation : ΔE chroma | — | ≤ 35 | 19,5–22,4 |
| Colorisation : colorfulness | — | dans [50, 90] | 53–71 |

La similarité d'identité ArcFace prévue initialement n'est pas mesurée (modèle
de reconnaissance non installé) ; elle est remplacée par le LPIPS visage et le
compromis fidélité/perception de GFPGAN est documenté.

### Stabilité vidéo

| Métrique | Cible | Mesuré |
|---|---|---|
| Fluctuation temporelle (erreur alignée par flux optique) | −40 % vs traitement naïf | −48 % |
| Interpolation 30→60 | erreur temporelle < « frame repeat » ; pas de tearing (revue) | testé |

### Performance (RTX 3050 4 Go)

| Métrique | Cible |
|---|---|
| Photo 1024 px, ×4 + visage | ≤ 15 s |
| Vidéo 480p, pipeline complet | ≥ 1,5 fps bout en bout (10 s en ≤ 3,5 min) |
| Pic VRAM | ≤ 3,5 Go |
| Chargement des modèles | ≤ 30 s |

### Robustesse / livraison

| Critère | Cible |
|---|---|
| Jeu de 20 entrées (portrait, groupe, N&B, bruitée, muette, avec son, 480p/720p/1080p) | 20/20 sans crash, audio 100 % |
| Déterminisme | sortie identique à graine fixe |
| Tests | ≥ 35 verts, CI sans GPU |
| Documentation | 100 % des chiffres reproductibles via les scripts |

## 7. Protocole de mesure

- **Banc synthétique (objectif)** : 20 visages/photos propres du domaine public,
  dégradés de façon contrôlée : downscale ×4 bicubique + flou gaussien + bruit +
  JPEG q=35 ; version niveaux de gris pour la colorisation. L'original propre
  sert de vérité terrain.
- **Jeu réel (preuve)** : vraies archives libres de droit (Internet Archive,
  Library of Congress, Wikimedia) : portraits anciens, films muets, vidéos
  basse résolution. Sans vérité terrain → revue VLM + avis humain + avant/après.
- **Baselines** : upscale bicubique ; vidéo traitée naïvement frame par frame.
- Le banc tourne en une commande et écrit un tableau JSON → markdown.

## 8. CLI et expérience

```
revive photo in.jpg --out out.png [--scale 2|4] [--colorize] [--no-face] [--device auto]
revive video in.mp4 --out out.mp4 [--scale 2] [--colorize] [--fps 60] [--max-frames N]
revive bench                      # lance le banc et affiche le tableau
```

- profils `--fast` / `--best` ;
- barre de progression pour la vidéo ;
- arrêt propre, pas de temp partiel laissé derrière ;
- fonctionne sans GPU (plus lent) et sans display (headless) ;
- page HTML statique pour comparer avant/après (pas de serveur web).

## 9. Livrables (fini = tout coché)

| # | Livrable |
|---|---|
| D1 | CLI photo + vidéo conforme au §8 |
| D2 | Comparaison avant/après : images côte à côte, vidéo split, page HTML |
| D3 | 3 cas réels fournis : scan ancien N&B, vidéo basse résolution, portrait dégradé |
| D4 | Showreel (30 s) + `README.md` public + `TECHNICAL.md` + `docs/CREDITS.md` |
| D5 | `scripts/bench.py`, `scripts/fetch_models.py`, ≥ 35 tests, CI sans GPU |
| D6 | Robustesse 20/20, VRAM ≤ 3,5 Go, déterminisme, démo en une commande |

## 10. Phases

| Phase | Contenu | Porte de sortie |
|---|---|---|
| **P0** | Médias réels téléchargés, banc + baselines chiffrées, faisabilité modèles (VRAM/temps/licences) | tableau de baseline publié |
| **P1** | Photo : upscale + visage | cibles qualité image atteintes |
| **P2** | Vidéo : upscale + visage suivi + audio | cibles perf + stabilité tenues |
| **P3** | Colorisation + interpolation + stabilisation temporelle | cibles colorisation/stabilité |
| **P4** | Empaquetage : CLI finale, démo, galerie, README, showreel, crédits | tous les livrables + D6 |

Chaque phase se termine par : démo exécutable, tests verts, bench re-mesuré,
note dans `TECHNICAL.md`.

## 11. Risques

- Dépendances fragiles sur Python 3.14 → passer par des poids ONNX/torch directs
  sans `basicsr`, isoler si besoin.
- VRAM 4 Go → tuilage, fp16, diminution des résolutions de travail.
- Scintillement des modèles frame par frame → stabilisation temporelle obligatoire
  (c'est la thèse technique du projet).
- Licences (CodeFormer non commercial) → GFPGAN par défaut, crédits explicites.
- Temps de calcul vidéo → traitement par lots assumé, borné en résolution.

## 12. Décisions

Validées le 2026-12-24 :

1. Nom du dépôt : `revive`.
2. Licence du code : MIT.
3. Documentation : français.
4. Interface : CLI + comparateur HTML autonome (option A).
5. Colorisation : option `--colorize`, désactivée par défaut. Un modèle (DDColor)
   ajoute des couleurs plausibles à une photo ou une vidéo en noir et blanc
   (peaux, ciel, vêtements) ; ce sont des couleurs estimées, pas les couleurs
   d'origine.
6. Interpolation : option `--fps 60`, désactivée par défaut. Un modèle (RIFE)
   fabrique des images intermédiaires pour rendre un mouvement plus fluide
   (30 → 60 images par seconde) ; le mouvement est inventé entre deux frames.
7. Restauration visage par défaut : GFPGAN (Apache-2.0) ; CodeFormer en option
   (licence non commerciale).
8. Limites par défaut : photo ≤ 4096 px, vidéo ≤ 1080p / 60 s.

### Interface (tranchée le 2026-12-24)

CLI + **fichier HTML autonome** par traitement : curseur avant/après à glisser,
page générée sans serveur ni dépendance supplémentaire. Une galerie regroupe
plusieurs résultats.
