"""Stabilisation temporelle : flux optique + mélange pondéré par la cohérence."""
import cv2
import numpy as np


def compute_flow(prev_gray: np.ndarray, cur_gray: np.ndarray) -> np.ndarray:
    """Flux optique dense (Farneback) entre deux images niveaux de gris."""
    return cv2.calcOpticalFlowFarneback(prev_gray, cur_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def warp_to_current(prev_img: np.ndarray, flow: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Ramène l'image précédente dans le repère de la frame courante."""
    h, w = prev_img.shape[:2]
    if scale != 1.0:
        flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) * scale
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = xx - flow[..., 0]
    map_y = yy - flow[..., 1]
    return cv2.remap(prev_img, map_x, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


class Stabilizer:
    """Atténue le scintillement entre frames sans freiner les zones en mouvement."""

    def __init__(self, beta: float = 0.45, tolerance: float = 22.0):
        self.beta = float(beta)
        self.tolerance = float(tolerance)
        self.prev_out: np.ndarray | None = None
        self.prev_gray: np.ndarray | None = None

    def reset(self) -> None:
        self.prev_out = self.prev_gray = None

    def step(self, out: np.ndarray, src_gray: np.ndarray) -> np.ndarray:
        """Applique le mélange temporel à la sortie (même résolution que src × échelle)."""
        if (self.prev_out is None or self.prev_gray is None
                or self.prev_gray.shape != src_gray.shape
                or self.prev_out.shape != out.shape):
            self.prev_out = out.copy()
            self.prev_gray = src_gray.copy()
            return out
        flow = compute_flow(self.prev_gray, src_gray)
        scale = out.shape[1] / max(src_gray.shape[1], 1)
        warped = warp_to_current(self.prev_out, flow, scale)
        diff = cv2.blur(np.abs(warped.astype(np.float32) - out.astype(np.float32)).mean(axis=2),
                        (7, 7))
        w = self.beta * np.exp(-diff / max(self.tolerance, 1e-3))
        w = w[..., None]
        blended = out.astype(np.float32) * (1.0 - w) + warped.astype(np.float32) * w
        result = np.clip(blended, 0, 255).astype(np.uint8)
        self.prev_out = result.copy()
        self.prev_gray = src_gray.copy()
        return result


def temporal_error(frames: list[np.ndarray]) -> float:
    """Erreur temporelle alignée par flux optique (plus bas = plus stable)."""
    if len(frames) < 2:
        return 0.0
    values = []
    for prev, cur in zip(frames, frames[1:]):
        g0 = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY)
        flow = compute_flow(g0, g1)
        warped = warp_to_current(prev, flow)
        mask = cv2.erode(np.ones(g0.shape, np.uint8), np.ones((9, 9), np.uint8)) > 0
        values.append(float(np.abs(warped.astype(np.float32) - cur.astype(np.float32))[mask].mean()))
    return float(np.mean(values))
