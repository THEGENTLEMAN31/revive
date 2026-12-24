"""Indices de couleur (« pinceau ») : l'utilisateur désigne une zone et sa couleur.

L'outil propage l'indice dans la zone connexe de même luminance (flood fill sur
le canal L), avec un bord doux, puis remplace les canaux a/b prédits par
DDColor dans cette zone. Objectif : corriger un objet que le modèle a colorié
de travers (panneau STOP violet, orchidée verte...).
"""
from dataclasses import dataclass

import cv2
import numpy as np

NAMED = {
    "red": (220, 30, 30), "rouge": (220, 30, 30),
    "blue": (30, 60, 220), "bleu": (30, 60, 220),
    "green": (30, 160, 60), "vert": (30, 160, 60),
    "yellow": (240, 210, 30), "jaune": (240, 210, 30),
    "white": (245, 245, 245), "blanc": (245, 245, 245),
    "black": (20, 20, 20), "noir": (20, 20, 20),
    "orange": (240, 130, 30), "pink": (235, 105, 160), "rose": (235, 105, 160),
    "brown": (120, 70, 35), "marron": (120, 70, 35),
    "grey": (128, 128, 128), "gray": (128, 128, 128), "gris": (128, 128, 128),
    "skin": (224, 172, 140), "peau": (224, 172, 140),
}


@dataclass
class Hint:
    """Un indice : position (pixels) et couleur RGB."""

    x: int
    y: int
    rgb: tuple[int, int, int]


def parse_hint(text: str) -> Hint:
    """Parse 'x,y,couleur' (couleur = #RRGGBB ou nom anglais/français)."""
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Indice invalide '{text}', attendu x,y,#RRGGBB ou x,y,rouge")
    x, y = int(float(parts[0])), int(float(parts[1]))
    c = parts[2].lower()
    if c.startswith("#"):
        h = c[1:]
        if len(h) == 3:
            h = "".join(ch * 2 for ch in h)
        if len(h) != 6:
            raise ValueError(f"Couleur hex invalide: {text}")
        rgb = (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    elif c in NAMED:
        rgb = NAMED[c]
    else:
        raise ValueError(f"Couleur inconnue '{c}' (utilisez #RRGGBB ou un nom)")
    return Hint(x, y, rgb)


def _rgb_to_lab_ab(rgb: tuple[int, int, int]) -> tuple[float, float]:
    """RGB 0..255 -> canaux (a, b) Lab OpenCV (float32, ~[-127,127])."""
    px = np.array([[rgb[::-1]]], dtype=np.float32) / 255.0  # OpenCV attend BGR
    lab = cv2.cvtColor(px, cv2.COLOR_BGR2Lab)[0, 0]
    return float(lab[1]), float(lab[2])


def region_mask(gray: np.ndarray, x: int, y: int, tolerance: int = 16) -> np.ndarray:
    """Masque (H,W) float32 [0,1] de la zone entourée d'edges contenant (x,y).

    Approche « baguette magique » : les contours (Canny) servent de murs, on
    prend la composante connexe du point, puis on remplit les trous (lettres,
    motifs) par le contour extérieur.
    """
    h, w = gray.shape[:2]
    x = min(max(int(x), 0), w - 1)
    y = min(max(int(y), 0), h - 1)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    walls = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    free = (walls == 0).astype(np.uint8)
    _, labels = cv2.connectedComponents(free)
    label = labels[y, x]
    if label == 0:
        # point tombé sur un contour : cherche le pixel libre le plus proche
        r = 6
        window = labels[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1]
        vals = window[window > 0]
        if vals.size:
            label = int(np.bincount(vals).argmax())
    region = (labels == label).astype(np.uint8) if label > 0 else np.zeros((h, w), np.uint8)
    area = region.mean()
    if area < 0.0005 or area > 0.35:
        radius = max(min(h, w) * 0.04, 4.0)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        region = (((xx - x) ** 2 + (yy - y) ** 2) <= radius ** 2).astype(np.uint8)
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros((h, w), np.uint8)
    if contours:
        cv2.drawContours(filled, contours, -1, 1, thickness=-1)
    soft = cv2.GaussianBlur(filled.astype(np.float32), (0, 0), 3.0)
    return np.clip(soft, 0.0, 1.0)


def apply_hints(ab: np.ndarray, l: np.ndarray, bgr: np.ndarray,
                hints: list[Hint], tolerance: int = 16,
                strength: float = 0.94) -> np.ndarray:
    """Remplace les canaux a/b prédits par la couleur des indices dans leurs zones."""
    out = ab.copy()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    for hint in hints:
        base = region_mask(gray, hint.x, hint.y, tolerance)
        seed = float(gray[min(max(hint.y, 0), gray.shape[0] - 1),
                          min(max(hint.x, 0), gray.shape[1] - 1)])
        gate = np.exp(-((gray.astype(np.float32) - seed) ** 2) / (2.0 * 32.0 ** 2))
        m = (base * gate)[..., None] * float(strength)
        ta, tb = _rgb_to_lab_ab(hint.rgb)
        target = np.array([ta, tb], dtype=np.float32)[None, None, :]
        out = out * (1.0 - m) + target * m
    return out
