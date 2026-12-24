"""Chargement et inférence des modèles : upscale, couleur, interpolation."""
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .config import MODELS_DIR, MODEL_SPECS
from .vendor.ddcolor.model import DDColor
from .vendor.esrgan.rrdbnet_arch import RRDBNet
from .vendor.esrgan.srvgg_arch import SRVGGNetCompact
from .vendor.rife.IFNet_HDv3 import IFNet


def model_path(key: str) -> Path:
    """Chemin local d'un modèle déclaré dans config.MODEL_SPECS."""
    return MODELS_DIR / MODEL_SPECS[key]["file"]


def model_ready(key: str) -> bool:
    return model_path(key).is_file()


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class Upscaler:
    """Super-résolution Real-ESRGAN avec découpage en tuiles (4 Go de VRAM)."""

    KINDS = {
        "x2": ("realesrgan_x2plus", 2),
        "x4": ("realesr_general_x4v3", 4),
    }

    def __init__(self, kind: str, device: torch.device, tile: int = 256):
        if kind not in self.KINDS:
            raise ValueError(f"Upscaler inconnu: {kind}")
        self.kind = kind
        key, self.scale = self.KINDS[kind]
        self.device = device
        self.tile = int(tile)
        if key == "realesrgan_x2plus":
            self.net = RRDBNet(3, 3, scale=2, num_feat=64, num_block=23, num_grow_ch=32)
        else:
            self.net = SRVGGNetCompact(3, 3, 64, 32, 4, "prelu")
        state = torch.load(model_path(key), map_location="cpu")
        state = state.get("params_ema", state.get("params", state))
        self.net.load_state_dict(state, strict=True)
        self.net.to(device).eval()

    @torch.no_grad()
    def _run(self, bgr: np.ndarray) -> np.ndarray:
        h0, w0 = bgr.shape[:2]
        pad_h, pad_w = (-h0) % 8, (-w0) % 8
        if pad_h or pad_w:
            bgr = cv2.copyMakeBorder(bgr, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
        x = torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1])).permute(2, 0, 1)
        x = x.float().unsqueeze(0).div(255.0).to(self.device)
        y = self.net(x).clamp(0.0, 1.0)
        out = (y[0].permute(1, 2, 0).float().cpu().numpy() * 255.0).round().astype(np.uint8)
        out = out[:h0 * self.scale, :w0 * self.scale, ::-1]
        return np.ascontiguousarray(out)

    def upscale(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        if h * w <= self.tile * self.tile * 2:
            return self._run(bgr)
        s, t, o = self.scale, self.tile, 24
        out = np.zeros((h * s, w * s, 3), np.uint8)
        for y0 in range(0, h, t):
            for x0 in range(0, w, t):
                y1, x1 = min(y0 + t, h), min(x0 + t, w)
                cy0, cx0 = max(y0 - o, 0), max(x0 - o, 0)
                cy1, cx1 = min(y1 + o, h), min(x1 + o, w)
                up = self._run(bgr[cy0:cy1, cx0:cx1])
                oy, ox = (y0 - cy0) * s, (x0 - cx0) * s
                out[y0 * s:y1 * s, x0 * s:x1 * s] = up[oy:oy + (y1 - y0) * s,
                                                         ox:ox + (x1 - x0) * s]
        return out


class Colorizer:
    """DDColor : ajoute des canaux a/b plausibles à une image en niveaux de gris."""

    INPUT = 512

    def __init__(self, device: torch.device, large: bool = False):
        self.device = device
        self.large = large
        enc = "convnext-l" if large else "convnext-t"
        self.net = DDColor(
            encoder_name=enc, decoder_name="MultiScaleColorDecoder",
            input_size=[self.INPUT, self.INPUT], num_output_channels=2,
            last_norm="Spectral", do_normalize=False, num_queries=100,
            num_scales=3, dec_layers=9)
        key = "ddcolor_large" if large else "ddcolor_tiny"
        state = torch.load(model_path(key), map_location="cpu")
        state = state.get("params", state)
        self.net.load_state_dict(state, strict=False)
        self.net.to(device).eval()

    @torch.no_grad()
    def chroma(self, bgr: np.ndarray) -> np.ndarray:
        """Retourne les canaux ab (H, W, 2) au format Lab OpenCV pour cette image."""
        h, w = bgr.shape[:2]
        rgb = bgr[:, :, ::-1].astype(np.float32) / 255.0
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)
        l = lab[:, :, 0:1]
        small = cv2.resize(bgr, (self.INPUT, self.INPUT), interpolation=cv2.INTER_AREA)
        rgb_s = small[:, :, ::-1].astype(np.float32) / 255.0
        lab_s = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2Lab)
        zeros = np.zeros_like(lab_s[:, :, 0:1])
        gray = np.concatenate([lab_s[:, :, 0:1], zeros, zeros], axis=-1)
        gray_rgb = cv2.cvtColor(gray, cv2.COLOR_Lab2RGB)
        x = torch.from_numpy(np.ascontiguousarray(gray_rgb.transpose(2, 0, 1)))
        x = x.float().unsqueeze(0).to(self.device)
        ab = self.net(x)[0].float().cpu()
        ab = F.interpolate(ab.unsqueeze(0), size=(h, w), mode="bilinear",
                           align_corners=False)[0].permute(1, 2, 0).numpy()
        return ab, l

    def colorize(self, bgr: np.ndarray, hints=None) -> np.ndarray:
        ab, l = self.chroma(bgr)
        if hints:
            from .hints import apply_hints
            ab = apply_hints(ab, l, bgr, list(hints))
        lab = np.concatenate([l, ab], axis=-1).astype(np.float32)
        rgb = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
        return np.clip(rgb * 255.0, 0, 255).round().astype(np.uint8)[:, :, ::-1]


class Interpolator:
    """RIFE (Practical-RIFE v4.x) : fabrique l'image intermédiaire entre deux frames."""

    def __init__(self, device: torch.device):
        self.device = device
        self.net = IFNet()
        state = torch.load(model_path("rife"), map_location="cpu")
        if any(k.startswith("module.") for k in state):
            state = {k.replace("module.", ""): v for k, v in state.items()}
        self.net.load_state_dict(state, strict=False)
        self.net.to(device).eval()

    @torch.no_grad()
    def interpolate(self, a_bgr: np.ndarray, b_bgr: np.ndarray,
                    timestep: float = 0.5) -> np.ndarray:
        h, w = a_bgr.shape[:2]
        ph, pw = (64 - h % 64) % 64, (64 - w % 64) % 64
        a = np.ascontiguousarray(a_bgr[:, :, ::-1])
        b = np.ascontiguousarray(b_bgr[:, :, ::-1])
        if ph or pw:
            a = np.pad(a, ((0, ph), (0, pw), (0, 0)), mode="edge")
            b = np.pad(b, ((0, ph), (0, pw), (0, 0)), mode="edge")
        ta = torch.from_numpy(a).permute(2, 0, 1).float().unsqueeze(0).div(255.0)
        tb = torch.from_numpy(b).permute(2, 0, 1).float().unsqueeze(0).div(255.0)
        imgs = torch.cat((ta, tb), 1).to(self.device)
        _, _, merged = self.net(imgs, timestep, [16.0, 8.0, 4.0, 2.0, 1.0])
        out = merged[-1][0, :, :h, :w].clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
        return (out * 255.0).round().astype(np.uint8)[:, :, ::-1]
