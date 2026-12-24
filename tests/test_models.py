"""Tests des modèles (ignorés si les poids ne sont pas téléchargés)."""
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from revive.config import ROOT
from revive.faces import FaceDetector, align_face
from revive.metrics import colorfulness
from revive.models import (Colorizer, Interpolator, Upscaler, model_ready,
                           pick_device)
from revive.pipeline import Options, Restorer, restore

MEDIA = ROOT / "docs" / "media"
GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA indisponible")


def _needs(key):
    return pytest.mark.skipif(not model_ready(key), reason=f"poids {key} absent")


@pytest.fixture(scope="module")
def dev():
    return pick_device("cpu")


def _small(seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (40, 40, 3), dtype=np.uint8)


@_needs("realesr_general_x4v3")
def test_upscaler_x4_shape(dev):
    out = Upscaler("x4", dev).upscale(_small())
    assert out.shape == (160, 160, 3)


@_needs("realesrgan_x2plus")
def test_upscaler_x2_shape(dev):
    out = Upscaler("x2", dev).upscale(_small())
    assert out.shape == (80, 80, 3)


@_needs("realesr_general_x4v3")
@pytest.mark.parametrize("shape", [(33, 47, 3), (64, 32, 3)])
def test_upscaler_handles_odd_sizes(dev, shape):
    img = np.zeros(shape, np.uint8)
    out = Upscaler("x4", dev).upscale(img)
    assert out.shape[:2] == (shape[0] * 4, shape[1] * 4)


@_needs("realesr_general_x4v3")
def test_upscaler_tiling_matches_whole(dev):
    up = Upscaler("x4", dev, tile=32)
    img = np.random.default_rng(1).integers(0, 255, (96, 96, 3), dtype=np.uint8)
    tiled = up.upscale(img)
    whole = up._run(img)
    assert tiled.shape == whole.shape
    diff = np.abs(tiled.astype(np.int16) - whole.astype(np.int16)).mean()
    assert diff < 8


@_needs("ddcolor_tiny")
def test_colorizer_returns_color(dev):
    gray = np.full((64, 64, 3), 120, np.uint8)
    out = Colorizer(dev).colorize(gray)
    assert out.shape == gray.shape
    assert colorfulness(out) >= colorfulness(gray)


@_needs("rife")
@pytest.mark.parametrize("shape", [(64, 64, 3), (80, 128, 3)])
def test_interpolator_shapes(dev, shape):
    a = np.random.default_rng(0).integers(0, 255, shape, dtype=np.uint8)
    b = np.roll(a, 2, axis=1)
    out = Interpolator(dev).interpolate(a, b, 0.5)
    assert out.shape == a.shape


@_needs("rife")
def test_interpolator_identical_frames(dev):
    a = cv2.resize(cv2.imread(str(MEDIA / "daguerre_portrait.jpg")), (96, 96))
    out = Interpolator(dev).interpolate(a, a, 0.5)
    assert np.abs(out.astype(np.int16) - a.astype(np.int16)).mean() < 6


@_needs("gfpgan_v1.4")
def test_face_enhancer_on_aligned_crop(dev):
    from revive.config import MODELS_DIR
    from revive.faces import FaceEnhancer

    img = cv2.imread(str(MEDIA / "portrait_kalpana.jpg"))
    if img is None:
        pytest.skip("portrait absent")
    face = FaceDetector(0.6).detect(img)[0]
    crop, _ = align_face(img, face.landmarks)
    enh = FaceEnhancer(dev)
    enh.load(str(MODELS_DIR / "GFPGANv1.4.pth"))
    out = enh.enhance(crop)
    assert out.shape == (512, 512, 3)


@_needs("realesr_general_x4v3")
def test_restore_photo_writes_files(tmp_path, dev):
    src = tmp_path / "in.png"
    cv2.imwrite(str(src), cv2.resize(cv2.imread(str(MEDIA / "daguerre_portrait.jpg")), (96, 96)))
    opt = Options(device="cpu", scale=4, fast=True, face=False)
    dst = restore(src, tmp_path / "out.png", opt)
    img = cv2.imread(str(dst))
    assert img is not None and img.shape[0] == 384 and img.shape[1] == 384
    assert (tmp_path / "out.html").exists()


@_needs("realesr_general_x4v3")
def test_restore_photo_scale_two_with_fast(dev):
    r = Restorer(Options(device="cpu", scale=2, fast=True, face=False))
    out = r.enhance_frame(_small())
    assert out.shape[:2] == (80, 80)


@_needs("codeformer")
def test_codeformer_enhancer_on_aligned_crop(dev):
    from revive.config import MODELS_DIR
    from revive.faces import CodeFormerEnhancer

    img = cv2.imread(str(MEDIA / "portrait_kalpana.jpg"))
    if img is None:
        pytest.skip("portrait absent")
    face = FaceDetector(0.6).detect(img)[0]
    crop, _ = align_face(img, face.landmarks)
    enh = CodeFormerEnhancer(dev, fidelity=0.8)
    enh.load(str(MODELS_DIR / "codeformer.pth"))
    out = enh.enhance(crop, detail=0.8)
    assert out.shape == (512, 512, 3)
