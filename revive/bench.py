"""Banc d'essai synthétique : qualité de restauration, couleur, stabilité."""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .config import ROOT
from .metrics import chroma_delta_e, colorfulness, lpips_distance, psnr, ssim
from .models import Colorizer, Upscaler, model_ready, pick_device
from .temporal import Stabilizer, temporal_error

MEDIA = ROOT / "docs" / "media"
CLEAN = ["portrait_kalpana.jpg", "portrait_laurel.jpg"]


def degrade(img: np.ndarray, factor: int = 4, blur: float = 1.2,
            sigma: float = 3.0, quality: int = 35, seed: int = 0) -> np.ndarray:
    """Simule une vieille photo : basse résolution, flou, bruit, JPEG."""
    h, w = img.shape[:2]
    low = cv2.resize(img, (max(w // factor, 16), max(h // factor, 16)),
                     interpolation=cv2.INTER_AREA)
    if blur > 0:
        low = cv2.GaussianBlur(low, (0, 0), blur)
    rng = np.random.default_rng(seed)
    if sigma > 0:
        low = np.clip(low.astype(np.float32) + rng.normal(0, sigma, low.shape), 0, 255).astype(np.uint8)
    if quality:
        ok, buf = cv2.imencode(".jpg", low, [cv2.IMWRITE_JPEG_QUALITY, quality])
        low = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return low


def _load(name: str, max_side: int = 1024) -> np.ndarray:
    img = cv2.imread(str(MEDIA / name))
    if img is None:
        raise ValueError(f"Image du banc introuvable: {name}")
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return img


def _fit(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if (img.shape[1], img.shape[0]) == size:
        return img
    return cv2.resize(img, size, interpolation=cv2.INTER_CUBIC)


def _sr_bench(device: torch.device, quick: bool) -> list[dict]:
    rows = []
    up2 = Upscaler("x2", device)
    up4 = Upscaler("x4", device)
    for name in CLEAN:
        clean = _load(name, 1024 if not quick else 768)
        size = (clean.shape[1], clean.shape[0])
        for factor, up, label in ((2, up2, "x2plus"), (4, up4, "x4v3")):
            low = degrade(clean, factor=factor)
            base = _fit(low, size)
            t0 = time.time()
            sr = up.upscale(low)
            dt = time.time() - t0
            sr = _fit(sr, size)
            rows.append({
                "image": name, "model": label, "factor": factor,
                "psnr_base": psnr(base, clean), "ssim_base": ssim(base, clean),
                "psnr": psnr(sr, clean), "ssim": ssim(sr, clean),
                "lpips_base": lpips_distance(base, clean, str(device)),
                "lpips": lpips_distance(sr, clean, str(device)),
                "time_s": dt,
            })
    return rows


def _face_bench(device: torch.device) -> dict:
    from .faces import CodeFormerEnhancer
    from .config import MODELS_DIR

    enh = CodeFormerEnhancer(device)
    enh.load(str(MODELS_DIR / "codeformer.pth"))
    up4 = Upscaler("x4", device)
    clean = _load(CLEAN[0], 1024)
    size = (clean.shape[1], clean.shape[0])
    low = degrade(clean, factor=4, blur=1.6, sigma=4.0)
    sr = _fit(up4.upscale(low), size)
    with_face = _fit(enh.restore(sr, 0.6, 0.8), size)
    return {
        "psnr_sr": psnr(sr, clean), "psnr_face": psnr(with_face, clean),
        "ssim_sr": ssim(sr, clean), "ssim_face": ssim(with_face, clean),
        "lpips_sr": lpips_distance(sr, clean, str(device)),
        "lpips_face": lpips_distance(with_face, clean, str(device)),
    }


def _color_bench(device: torch.device) -> list[dict]:
    col = Colorizer(device, large=model_ready("ddcolor_large"))
    out = []
    for name in CLEAN:
        clean = _load(name, 768)
        tile = clean.shape[1]
        clean = cv2.resize(clean, (tile, int(clean.shape[0])), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        t0 = time.time()
        colored = col.colorize(gray)
        out.append({
            "image": name, "delta_e_chroma": chroma_delta_e(colored, clean),
            "colorfulness": colorfulness(colored),
            "colorfulness_ref": colorfulness(clean),
            "time_s": time.time() - t0,
        })
    return out


def _temporal_bench(device: torch.device) -> dict:
    """Scène fixe + dégradation indépendante par frame (scintillement typique)."""
    up2 = Upscaler("x2", device)
    clean = _load(CLEAN[0], 1280)
    win = clean[160:480, 300:780]
    frames = []
    for i in range(8):
        low = degrade(win, factor=2, blur=0.8, sigma=2.0, seed=i)
        frames.append(cv2.resize(up2.upscale(low), (480, 320)))
    naive = temporal_error(frames)
    stab = Stabilizer()
    st_frames = []
    for f in frames:
        g = cv2.cvtColor(cv2.resize(f, (240, 160)), cv2.COLOR_BGR2GRAY)
        st_frames.append(stab.step(f, g))
    return {"temporal_naive": naive, "temporal_stable": temporal_error(st_frames)}


def _table(report: dict) -> str:
    lines = ["## Super-résolution (banc synthétique)", "",
             "| Image | Modèle | PSNR bicubique | PSNR Revive | SSIM bicubique | SSIM Revive | LPIPS bicubique | LPIPS Revive |",
             "|---|---|---|---|---|---|---|---|"]
    for r in report["sr"]:
        lines.append(
            f"| {r['image']} | {r['model']} | {r['psnr_base']:.2f} | {r['psnr']:.2f} | "
            f"{r['ssim_base']:.3f} | {r['ssim']:.3f} | {r['lpips_base']:.3f} | {r['lpips']:.3f} |")
    f = report["face"]
    lines += ["", "## Restauration du visage (dégradation ×4)", "",
              "| | PSNR | SSIM | LPIPS |", "|---|---|---|---|",
              f"| SR seul | {f['psnr_sr']:.2f} | {f['ssim_sr']:.3f} | {f['lpips_sr']:.3f} |",
              f"| SR + visage | {f['psnr_face']:.2f} | {f['ssim_face']:.3f} | {f['lpips_face']:.3f} |"]
    lines += ["", "## Colorisation (N&B -> couleur)", "",
              "| Image | ΔE chroma | Colorfulness | réf. |", "|---|---|---|---|"]
    for r in report["color"]:
        lines.append(f"| {r['image']} | {r['delta_e_chroma']:.1f} | "
                     f"{r['colorfulness']:.1f} | {r['colorfulness_ref']:.1f} |")
    t = report["temporal"]
    red = 100.0 * (1 - t["temporal_stable"] / max(t["temporal_naive"], 1e-6))
    lines += ["", "## Stabilité temporelle", "",
              f"- erreur temporelle naïf : {t['temporal_naive']:.2f}",
              f"- erreur temporelle stabilisée : {t['temporal_stable']:.2f}",
              f"- réduction : {red:.0f} %"]
    return "\n".join(lines)


def run_bench(device: str = "auto", quick: bool = False,
              out: Path | None = None) -> dict:
    """Lance le banc complet et retourne {table, ...mesures}."""
    dev = pick_device(device)
    report = {
        "sr": _sr_bench(dev, quick),
        "face": _face_bench(dev),
        "color": _color_bench(dev),
        "temporal": _temporal_bench(dev),
    }
    report["table"] = _table(report)
    if out:
        Path(out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
