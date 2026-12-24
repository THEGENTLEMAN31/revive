"""Tests des briques de base : métriques, visages, stabilité, HTML, CLI."""
import base64
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from revive.bench import degrade
from revive.cli import build_parser, ensure_models
from revive.compare import write_photo_html, write_video_html
from revive.config import FFHQ_TEMPLATE, MODEL_SPECS, ROOT
from revive.faces import (FaceDetector, _mask, align_face, paste_aligned)
from revive.metrics import (chroma_delta_e, colorfulness, gaussian_window, lpips_distance,
                            psnr, ssim)
from revive.pipeline import Options, is_gray
from revive.temporal import (Stabilizer, compute_flow, temporal_error, warp_to_current)

MEDIA = ROOT / "docs" / "media"


def _img(h=64, w=64, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


@pytest.mark.parametrize("h,w", [(32, 32), (48, 64), (80, 40)])
def test_psnr_ssim_identity(h, w):
    a = _img(h, w)
    assert psnr(a, a) > 90
    assert ssim(a, a) == pytest.approx(1.0, abs=1e-3)


def test_psnr_responds_to_noise():
    a = _img(64, 64)
    b = np.clip(a.astype(np.int16) + 10, 0, 255).astype(np.uint8)
    assert psnr(a, b) < psnr(a, a)
    assert 0.0 <= ssim(a, b) < 1.0


def test_ssim_gaussian_window_normalised():
    k = gaussian_window(11, 1.5, 3)
    assert k.shape == (3, 1, 11, 11)
    assert float(k.sum()) == pytest.approx(3.0, rel=1e-4)


def test_colorfulness_gray_vs_color():
    gray = cv2.cvtColor(cv2.cvtColor(_img(64, 64), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    assert colorfulness(gray) < 5
    color = np.zeros((32, 32, 3), np.uint8)
    color[:, :16] = (0, 0, 255)
    color[:, 16:] = (0, 255, 0)
    assert colorfulness(color) > 20


def test_chroma_delta_e_zero_for_same_image():
    a = _img(48, 48)
    assert chroma_delta_e(a, a) < 1e-3


def test_is_gray():
    a = _img(32, 32)
    g = cv2.cvtColor(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    assert is_gray(g)
    assert not is_gray(cv2.merge([np.zeros((32, 32), np.uint8),
                                   np.zeros((32, 32), np.uint8),
                                   np.full((32, 32), 200, np.uint8)]))


def test_align_face_on_template():
    img = _img(512, 512)
    lm = np.array(FFHQ_TEMPLATE, np.float32)
    crop, matrix = align_face(img, lm)
    assert crop.shape == (512, 512, 3)
    assert matrix.shape == (2, 3)
    err = np.abs(crop.astype(np.int16) - img.astype(np.int16)).mean()
    assert err < 1.0


def test_paste_aligned_identity_roundtrip():
    img = _img(600, 600)
    lm = np.array(FFHQ_TEMPLATE, np.float32)
    crop, matrix = align_face(img, lm)
    out = paste_aligned(img, crop, matrix, alpha=1.0)
    assert out.shape == img.shape
    assert np.abs(out.astype(np.int16) - img.astype(np.int16)).mean() == pytest.approx(0, abs=2)


def test_paste_aligned_alpha_zero_is_noop():
    img = _img(600, 600)
    lm = np.array(FFHQ_TEMPLATE, np.float32)
    crop, matrix = align_face(img, lm)
    out = paste_aligned(img, np.full_like(crop, 255), matrix, alpha=0.0)
    assert np.array_equal(out, img)


def test_mask_is_soft_ellipse():
    m = _mask(256)
    assert m.shape == (256, 256) and m.dtype == np.float32
    assert m[128, 128] == pytest.approx(1.0)
    assert m[0, 0] == 0.0
    assert m.min() >= 0.0 and m.max() <= 1.0


def test_warp_to_current_compensates_translation():
    img = _img(96, 96)
    shifted = np.roll(img, 4, axis=1)
    flow = compute_flow(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                        cv2.cvtColor(shifted, cv2.COLOR_BGR2GRAY))
    warped = warp_to_current(img, flow)
    inner = slice(12, -12)
    e_warped = np.abs(warped[inner].astype(np.float32) - shifted[inner].astype(np.float32)).mean()
    e_plain = np.abs(img[inner].astype(np.float32) - shifted[inner].astype(np.float32)).mean()
    assert e_warped < e_plain


def test_stabilizer_reduces_flicker():
    rng = np.random.default_rng(0)
    base = rng.integers(60, 200, (96, 128, 3), dtype=np.uint8)
    frames = [np.clip(base.astype(np.int16) + rng.normal(0, 18, base.shape), 0, 255).astype(np.uint8)
              for _ in range(8)]
    stab = Stabilizer()
    out = [stab.step(f, cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)) for f in frames]
    assert temporal_error(out) < temporal_error(frames)


def test_temporal_error_zero_for_constant_frames():
    img = _img(64, 64)
    assert temporal_error([img, img, img]) < 0.3
    assert temporal_error([img]) == 0.0


def test_degrade_changes_image():
    clean = _img(128, 128)
    low = degrade(clean, factor=4, blur=1.0, sigma=2.0)
    assert low.shape[0] < clean.shape[0] and low.shape[1] < clean.shape[1]


def test_photo_html_is_standalone(tmp_path):
    a, b = _img(80, 120), _img(80, 120, seed=3)
    path = write_photo_html(a, b, tmp_path / "compare.html")
    text = path.read_text(encoding="utf-8")
    assert "data:image/jpeg;base64," in text
    assert text.count("data:image/jpeg;base64,") == 2
    raw = text.split("data:image/jpeg;base64,")[1].split('"')[0]
    assert len(base64.b64decode(raw)) > 100


def test_video_html_references_files(tmp_path):
    (tmp_path / "a.mp4").write_bytes(b"x")
    path = write_video_html(tmp_path / "a.mp4", tmp_path / "b.mp4", tmp_path / "v.html")
    text = path.read_text(encoding="utf-8")
    assert 'src="a.mp4"' in text and "<video" in text


def test_cli_parser_photo():
    args = build_parser().parse_args(["photo", "in.jpg", "--scale", "4", "--fast"])
    assert args.cmd == "photo" and args.scale == 4 and args.fast


def test_cli_parser_video():
    args = build_parser().parse_args(["video", "in.mp4", "--fps", "60", "--max-frames", "5"])
    assert args.fps == 60 and args.max_frames == 5


def test_cli_parser_bench():
    args = build_parser().parse_args(["bench", "--quick"])
    assert args.cmd == "bench" and args.quick


def test_ensure_models_reports_missing(monkeypatch):
    import revive.cli as cli
    monkeypatch.setattr(cli, "model_ready", lambda key: False)
    with pytest.raises(ValueError):
        ensure_models(Options(scale=4, face=True, colorize=True, interp_fps=60))


def test_config_models_have_sha_and_url():
    for key, spec in MODEL_SPECS.items():
        assert spec["url"].startswith("http")
        assert len(spec["sha256"]) == 64
        assert spec["license"]


def test_face_detector_finds_face_on_clean_portrait():
    img = cv2.imread(str(MEDIA / "portrait_kalpana.jpg"))
    if img is None:
        pytest.skip("média absent")
    faces = FaceDetector(0.6).detect(img)
    assert len(faces) >= 1
    assert len(faces[0].landmarks) == 5
    assert faces[0].score > 0.6


def test_options_defaults():
    o = Options()
    assert o.scale == 2 and o.face and not o.colorize
