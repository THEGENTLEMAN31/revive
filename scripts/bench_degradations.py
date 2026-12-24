"""Banc par type de dégradation : flou, bruit, JPEG, basse résolution, rayures, délavé.

    ./.venv/bin/python scripts/bench_degradations.py
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from revive.bench import CLEAN, _load
from revive.metrics import lpips_distance, psnr, ssim
from revive.models import Upscaler, pick_device


def degrade_lowres(img, f=4):
    return cv2.resize(img, (img.shape[1] // f, img.shape[0] // f), interpolation=cv2.INTER_AREA)


def degrade_blur(img):
    return cv2.GaussianBlur(img, (0, 0), 2.5)


def degrade_noise(img):
    rng = np.random.default_rng(0)
    return np.clip(img.astype(np.float32) + rng.normal(0, 18, img.shape), 0, 255).astype(np.uint8)


def degrade_jpeg(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 8])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def degrade_scratches(img):
    """Rayures claires et poussière blanches (dégâts de tirage)."""
    rng = np.random.default_rng(1)
    out = img.copy()
    h, w = img.shape[:2]
    for _ in range(14):
        x0 = int(rng.integers(0, w))
        cv2.line(out, (x0, 0), (x0 + int(rng.integers(-20, 20)), h),
                 (245, 245, 245), int(rng.integers(1, 3)))
    for _ in range(300):
        cv2.circle(out, (int(rng.integers(0, w)), int(rng.integers(0, h))),
                   int(rng.integers(1, 3)), (250, 250, 250), -1)
    return out


def degrade_fade(img):
    """Photo délavée : contraste écrasé et voile blanc."""
    out = img.astype(np.float32) * 0.45 + 255 * 0.35
    return np.clip(out, 0, 255).astype(np.uint8)


SCENARIOS = {
    "basse résolution ×4": degrade_lowres,
    "flou gaussien": degrade_blur,
    "bruit gaussien": degrade_noise,
    "JPEG q=8": degrade_jpeg,
    "rayures + poussière": degrade_scratches,
    "délavé": degrade_fade,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    dev = pick_device(args.device)
    up2 = Upscaler("x2", dev)
    up4 = Upscaler("x4", dev)
    name = args.image or next(n for n in CLEAN if n.endswith("kalpana.jpg"))
    clean = _load(name, 768)
    h, w = clean.shape[:2]
    print("| Dégradation | PSNR dégradé | PSNR Revive | SSIM dégradé | SSIM Revive | LPIPS dégradé | LPIPS Revive |")
    print("|---|---|---|---|---|---|---|")
    for label, fn in SCENARIOS.items():
        low = fn(clean)
        base = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)
        up = up4 if label.startswith("basse") else up2
        sr = cv2.resize(up.upscale(low), (w, h), interpolation=cv2.INTER_AREA)
        print(f"| {label} | {psnr(base, clean):.2f} | {psnr(sr, clean):.2f} | "
              f"{ssim(base, clean):.3f} | {ssim(sr, clean):.3f} | "
              f"{lpips_distance(base, clean, str(dev)):.3f} | "
              f"{lpips_distance(sr, clean, str(dev)):.3f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
