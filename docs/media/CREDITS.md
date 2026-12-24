# Médias et modèles : sources et licences

## Médias

| Fichier | Source | Auteur | Licence |
|---|---|---|---|
| `migrant_mother.jpg` | [Lange-MigrantMother02.jpg](https://en.wikipedia.org/wiki/File:Lange-MigrantMother02.jpg) | Dorothea Lange, 1936 (FSA / Library of Congress) | Domaine public |
| `daguerre_portrait.jpg` | [Louis Daguerre 2.jpg](https://en.wikipedia.org/wiki/File:Louis_Daguerre_2.jpg) | 1844 | Domaine public |
| `clip_market_street.mp4` | [A Trip Down Market Street](https://archive.org/details/TripDownMarketStreetrBeforeTheFire), 10 s extraites | Miles Brothers, 1906 | Domaine public |
| `niepce_1827.jpg` | [View from the Window at Le Gras](https://en.wikipedia.org/wiki/View_from_the_Window_at_Le_Gras) | Nicéphore Niépce, 1826-27 | Domaine public |
| `boulevard_1838.jpg` | [Boulevard du Temple](https://en.wikipedia.org/wiki/Boulevard_du_Temple_(photograph)) | Louis Daguerre, 1838 | Domaine public |
| `horse_1878.jpg` | [The Horse in Motion](https://en.wikipedia.org/wiki/The_Horse_in_Motion) | Eadweard Muybridge, 1878 | Domaine public |
| `demo_hint.jpg` (panneau STOP) | [STOP sign.jpg](https://en.wikipedia.org/wiki/Stop_sign) | Wikimedia Commons | CC BY-SA |
| `portrait_kalpana.jpg` | [Kalpana Chawla, NASA portrait](https://commons.wikimedia.org/wiki/File:Kalpana_Chawla,_NASA_photo_portrait_in_orange_suit.jpg) | NASA | Domaine public |
| `portrait_laurel.jpg` | [Laurel Clark, NASA portrait](https://commons.wikimedia.org/wiki/File:Laurel_Clark,_NASA_photo_portrait_in_blue_suit.jpg) | NASA | Domaine public |

Transformations : `clip_market_street.mp4` est un extrait de 10 s (début à 5 s,
H.264, sans audio) ; les portraits NASA sont réduits à 1280 px. Les autres
images sont les fichiers d'origine.

Les fichiers `demo_photo.jpg` et `demo_color.jpg` sont des sorties Revive
générées à partir de ces médias.

## Modèles (poids non versionnés, `scripts/fetch_models.py`)

| Modèle | Usage | Licence |
|---|---|---|
| Real-ESRGAN (`RealESRGAN_x2plus`, `realesr-general-x4v3`) | super-résolution | BSD-3-Clause |
| GFPGAN v1.4 | restauration de visage (option) | Apache-2.0 |
| CodeFormer | restauration de visage (défaut) | S-Lab 1.0 (non commercial) |
| DDColor (paper, large + tiny) | colorisation | Apache-2.0 |
| Practical-RIFE | interpolation de frames | MIT |
| YuNet (`face_detection_yunet_2023mar.onnx`) | détection de visage | MIT (OpenCV Zoo) |
