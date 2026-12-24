"""Détection (YuNet), alignement FFHQ et collage des visages restaurés."""
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .config import FFHQ_TEMPLATE, YUNET_PATH
from .vendor.gfpgan.gfpganv1_clean_arch import GFPGANv1Clean

FACE_SIZE = 512
MIN_FACE = 28


@dataclass
class Face:
    """Visage détecté : boîte (x, y, w, h), score et 5 landmarks."""

    box: tuple[float, float, float, float]
    score: float
    landmarks: np.ndarray


def _mask(size: int = FACE_SIZE, feather_frac: float = 0.18) -> np.ndarray:
    """Masque elliptique doux (float32 0..1) pour recoller le visage."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    r = np.sqrt((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / (size / 2)
    inner = 1.0 - feather_frac
    m = np.clip((1.0 - r) / feather_frac, 0.0, 1.0)
    m = np.where(r <= inner, 1.0, m)
    m = m * m * (3.0 - 2.0 * m)
    return m.astype(np.float32)


class FaceDetector:
    """Détecteur YuNet, tolérant aux grandes images."""

    MAX_SIDE = 640

    def __init__(self, conf: float = 0.6):
        self._fd = cv2.FaceDetectorYN.create(
            str(YUNET_PATH), "", (320, 320), conf, 0.3, 5000)

    def detect(self, bgr: np.ndarray) -> list[Face]:
        h, w = bgr.shape[:2]
        scale, src = 1.0, bgr
        if max(h, w) > self.MAX_SIDE:
            scale = self.MAX_SIDE / max(h, w)
            src = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))))
        self._fd.setInputSize((src.shape[1], src.shape[0]))
        _, dets = self._fd.detect(src)
        if dets is None:
            return []
        faces = []
        for row in dets:
            x, y, bw, bh = (float(v) for v in row[:4])
            score = float(row[14]) if len(row) >= 15 else float(row[4])
            pts = row[4:14].reshape(5, 2).astype(np.float32) / scale
            box = (x / scale, y / scale, bw / scale, bh / scale)
            if min(box[2], box[3]) < MIN_FACE:
                continue
            faces.append(Face(box=box, score=score, landmarks=pts))
        return sorted(faces, key=lambda f: f.score, reverse=True)


def align_face(bgr: np.ndarray, landmarks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recadre et aligne le visage sur le template FFHQ 512."""
    src = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    dst = np.asarray(FFHQ_TEMPLATE, dtype=np.float32)
    matrix, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if matrix is None:
        matrix = cv2.getAffineTransform(src[:3], dst[:3])
    crop = cv2.warpAffine(bgr, matrix, (FACE_SIZE, FACE_SIZE),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return crop, matrix


def paste_aligned(bgr: np.ndarray, restored: np.ndarray, matrix: np.ndarray,
                  alpha: float = 1.0) -> np.ndarray:
    """Ramène le visage restauré dans l'image d'origine avec un bord doux."""
    h, w = bgr.shape[:2]
    inv = cv2.invertAffineTransform(matrix)
    warped = cv2.warpAffine(restored, inv, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT)
    mask = cv2.warpAffine(_mask(), inv, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT)
    m = (mask * float(alpha))[..., None]
    out = bgr.astype(np.float32) * (1.0 - m) + warped.astype(np.float32) * m
    return np.clip(out, 0, 255).astype(np.uint8)


def _inject_detail(restored: np.ndarray, crop: np.ndarray, detail: float) -> np.ndarray:
    """Réinjecte les hautes fréquences du crop d'origine (rides, pores, grain)."""
    if detail <= 0.0:
        return restored
    low = cv2.GaussianBlur(crop.astype(np.float32), (0, 0), 2.0)
    out = restored.astype(np.float32) + float(detail) * (crop.astype(np.float32) - low)
    return np.clip(out, 0, 255).astype(np.uint8)


class FaceEnhancer:
    """Restauration GFPGAN des visages détectés dans une image."""

    def __init__(self, device: torch.device, strength: float = 1.0):
        self.device = device
        self.strength = float(strength)
        self.detector = FaceDetector()
        self.model = GFPGANv1Clean(
            out_size=FACE_SIZE, num_style_feat=512, channel_multiplier=2,
            decoder_load_path=None, fix_decoder=False, num_mlp=8,
            input_is_latent=True, different_w=True, narrow=1, sft_half=True)

    def load(self, path: str) -> None:
        state = torch.load(path, map_location="cpu")
        state = state.get("params_ema", state.get("params", state))
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def enhance(self, crop: np.ndarray, detail: float = 0.0) -> np.ndarray:
        """Restaure un crop aligné 512 (BGR uint8) -> BGR uint8.

        `detail` (0..1) réinjecte les hautes fréquences du crop d'origine :
        GFPGAN lisse la peau (rides, pores, boutons) ; ce détail les conserve.
        """
        rgb = crop[:, :, ::-1].astype(np.float32) / 127.5 - 1.0
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
        tensor = tensor.unsqueeze(0).to(self.device)
        out = self.model(tensor)
        if isinstance(out, tuple):
            out = out[0]
        out = (out[0].clamp(-1.0, 1.0).permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5
        out = np.clip(out[..., ::-1], 0, 255).astype(np.uint8)
        return _inject_detail(out, crop, detail)

    def restore(self, bgr: np.ndarray, strength: float | None = None,
                detail: float = 0.5) -> np.ndarray:
        """Détecte, restaure et recolle tous les visages d'une image."""
        alpha = self.strength if strength is None else float(strength)
        out = bgr
        for face in self.detector.detect(bgr):
            crop, matrix = align_face(bgr, face.landmarks)
            restored = self.enhance(crop, detail=detail)
            out = paste_aligned(out, restored, matrix, alpha=alpha)
        return out


class CodeFormerEnhancer:
    """Restauration CodeFormer : poids de fidélité w réglable pour garder rides et identité."""

    def __init__(self, device: torch.device, strength: float = 0.6, fidelity: float = 0.8):
        self.device = device
        self.strength = float(strength)
        self.fidelity = float(fidelity)
        self.detector = FaceDetector()
        self.net = None

    def load(self, path: str) -> None:
        from .vendor.codeformer.codeformer_arch import CodeFormer

        state = torch.load(path, map_location="cpu")
        state = state.get("params_ema", state)
        net = CodeFormer(dim_embd=512, n_head=8, n_layers=9, codebook_size=1024,
                         latent_size=256, connect_list=["32", "64", "128", "256"],
                         fix_modules=["quantize", "generator"])
        net.load_state_dict(state, strict=True)
        self.net = net.to(self.device).eval()

    @torch.no_grad()
    def enhance(self, crop: np.ndarray, detail: float = 0.0) -> np.ndarray:
        rgb = crop[:, :, ::-1].astype(np.float32) / 127.5 - 1.0
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
        tensor = tensor.unsqueeze(0).to(self.device)
        out = self.net(tensor, w=self.fidelity, adain=True)[0]
        out = (out[0].clamp(-1.0, 1.0).permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5
        out = np.clip(out[..., ::-1], 0, 255).astype(np.uint8)
        return _inject_detail(out, crop, detail)

    def restore(self, bgr: np.ndarray, strength: float | None = None,
                detail: float = 0.5) -> np.ndarray:
        alpha = self.strength if strength is None else float(strength)
        out = bgr
        for face in self.detector.detect(bgr):
            crop, matrix = align_face(bgr, face.landmarks)
            restored = self.enhance(crop, detail=detail)
            out = paste_aligned(out, restored, matrix, alpha=alpha)
        return out
