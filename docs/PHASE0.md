# Phase 0 — faisabilité et médias

Date : 2026-12-24. Machine : RTX 3050 Laptop 4 Go, Python 3.14.10,
torch 2.14.0+cu130, OpenCV 5.0.0.

## 1. Modèles : pitch mesuré sur la 3050

Chargement et inférence isolés, en fp32, batch 1 :

| Modèle | Rôle | Taille | Temps | Pic VRAM |
|---|---|---|---|---|
| `RealESRGAN_x2plus` | upscale ×2 | 64 Mo | 157 ms (256→512) | 0,29 Go |
| `realesr-general-x4v3` | upscale ×4 | 4,7 Mo | 40 ms (256→1024) | 0,05 Go |
| `GFPGANv1.4` (arch clean) | restauration visage 512 | 333 Mo | 112 ms / visage | 1,05 Go |
| `DDColor` tiny | colorisation 512 | 211 Mo | 580 ms | 1,14 Go |
| `Practical-RIFE` (flownet) | interpolation ×2 | 24 Mo | 15 ms (512) | 0,26 Go |

Total des poids : ~660 Mo (hors téléchargement, non versionnés).

Conséquences :

- **Le pipeline tient dans 4 Go** sans astuce de tuilage pour 512² (pic
  cumulé mesuré < 1,5 Go en libérant chaque modèle).
- Sans colorisation : upscale + visage ≈ 0,27 s/frame en 512² → ~3,5 fps.
- Avec colorisation : +0,58 s/frame → ~1,2 fps en 512².
  La cible « ≥ 1,5 fps en 480p pipeline complet » est **à revoir** : elle ne
  tient pas avec la colorisation. Décision à prendre en P1 (cf. §4).
- `realesr-general-x4v3` est 4× plus rapide que `RealESRGAN_x2plus` pour un
  rendu x4 : candidat sérieux par défaut en mode `--fast`.

## 2. Chaîne « visage » validée

- Les 5 landmarks YuNet (déjà utilisés sur SnapFace) + le template FFHQ 512
  donnent un alignement correct (`estimateAffinePartial2D`), testé sur un
  visage réel : GFPGAN restaure bien sur le crop aligné.
- Aucune dépendance `basicsr`/`facexlib` n'a pu être installée (échec de build
  sur Python 3.14) : les architectures nécessaires sont **vendorisées** en
  torch pur.
- Les opérations CUDA custom de StyleGAN2 (`upfirdn2d`, `fused_leaky_relu`)
  sont remplacées par des équivalents purement PyTorch, vérifiés au chargement
  des poids (`strict=True`).

## 3. Médias réels téléchargés

Voir `docs/media/CREDITS.md`.

- `migrant_mother.jpg` — Dorothea Lange, 1936, domaine public (FSA).
- `daguerre_portrait.jpg` — portrait de Louis Daguerre, 1844, domaine public.
- `clip_market_street.mp4` — *A Trip Down Market Street* (1906), 10 s extraites,
  320×240, noir et blanc, domaine public.

## 4. Décisions à trancher pour P1

1. **Perf avec colorisation** : garder la cible 1,5 fps (impossible en 512²
   avec DDColor) ou accepter un traitement par lots plus lent
   (~1,2 fps, 10 s de vidéo ≈ 4 min) — ou sortir la colorisation du
   pipeline « temps réel » et l'annoncer comme passe séparée.
2. **Modèle d'upscale par défaut** : `RealESRGAN_x2plus` (qualité, 157 ms) ou
   `realesr-general-x4v3` (rapide, 40 ms) → probablement `--fast` vs `--best`.

## 5. Suite (P1)

- Vendoriser 4 blocs (`esrgan`, `gfpgan`, `ddcolor`, `rife`) dans `revive/`.
- `scripts/fetch_models.py` (URLs, tailles, SHA-256, licences).
- CLI photo : upscale ×2/×4 → visage → sortie + HTML avant/après.
- Banc synthétique + baselines.
