"""Tests des indices de couleur (pinceau)."""
import cv2
import numpy as np
import pytest

from revive.hints import Hint, _rgb_to_lab_ab, apply_hints, parse_hint, region_mask


def test_parse_hint_hex():
    h = parse_hint("120,80,#cc1111")
    assert (h.x, h.y, h.rgb) == (120, 80, (204, 17, 17))


def test_parse_hint_named():
    h = parse_hint("10,20,red")
    assert h.rgb == (220, 30, 30)
    assert parse_hint("1,2,rouge").rgb == h.rgb


@pytest.mark.parametrize("bad", ["1,2", "x,2,red", "1,2,#zzzzzz", "1,2,inconnu"])
def test_parse_hint_invalid(bad):
    with pytest.raises(ValueError):
        parse_hint(bad)


def test_rgb_to_lab_ab_red_is_positive_a():
    a, b = _rgb_to_lab_ab((220, 30, 30))
    assert a > 40 and b > 20


def test_region_mask_isolates_a_square():
    gray = np.full((120, 120), 200, np.uint8)
    cv2.rectangle(gray, (30, 30), (90, 90), 60, -1)
    m = region_mask(gray, 60, 60)
    assert m[60, 60] > 0.8
    assert m[5, 5] < 0.05
    assert 0.2 < float(m.mean()) < 0.5


def test_region_mask_falls_back_to_disc_on_uniform_image():
    gray = np.full((120, 120), 120, np.uint8)
    m = region_mask(gray, 60, 60)
    assert m[60, 60] > 0.5
    assert m[5, 5] < 0.05


def test_apply_hints_turns_region_red():
    bgr = np.full((100, 100, 3), 100, np.uint8)
    cv2.rectangle(bgr, (25, 25), (75, 75), (40, 40, 40), -1)
    ab = np.zeros((100, 100, 2), np.float32)
    l = np.full((100, 100, 1), 50.0, np.float32)
    out = apply_hints(ab, l, bgr, [Hint(50, 50, (220, 30, 30))])
    assert out[50, 50, 0] > 30  # canal a positif = rouge
    assert abs(float(out[5, 5, 0])) < 1.0  # hors zone inchangé


def test_apply_hints_does_not_touch_white_letters():
    bgr = np.full((100, 100, 3), 60, np.uint8)
    cv2.rectangle(bgr, (40, 40), (60, 60), 230, -1)  # « lettre » claire
    ab = np.zeros((100, 100, 2), np.float32)
    l = np.full((100, 100, 1), 50.0, np.float32)
    out = apply_hints(ab, l, bgr, [Hint(30, 30, (220, 30, 30))])
    assert abs(float(out[50, 50, 0])) < 5.0  # la « lettre » claire reste neutre
    assert out[30, 30, 0] > 10  # la zone sombre devient rouge
