"""Pipelines de restauration : photo et vidéo (upscale, visage, couleur, 60 fps)."""
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from .compare import write_photo_html, write_video_html
from .faces import CodeFormerEnhancer, FaceEnhancer
from .models import Colorizer, Interpolator, Upscaler, model_ready, pick_device
from .temporal import Stabilizer

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass
class Options:
    """Options de restauration."""

    device: str = "auto"
    scale: int = 2
    fast: bool = False
    face: bool = True
    strength: float = 0.6
    colorize: bool = False
    interp_fps: int = 0
    max_frames: int | None = None
    tile: int = 256
    face_detail: float = 0.8
    face_model: str = "codeformer"
    fidelity: float = 0.8
    hints: list = field(default_factory=list)


def is_gray(bgr: np.ndarray) -> bool:
    """Détecte une image en niveaux de gris (faible saturation moyenne)."""
    if bgr.ndim == 2:
        return True
    diff = np.abs(bgr.astype(np.int16) - bgr.mean(axis=2, keepdims=True).astype(np.int16))
    return float(diff.mean()) < 4.0


class Restorer:
    """Charge les modèles à la demande et expose le traitement d'une frame."""

    def __init__(self, opt: Options):
        self.opt = opt
        self.device = pick_device(opt.device)
        self._up: Upscaler | None = None
        self._face: FaceEnhancer | None = None
        self._color: Colorizer | None = None
        self._interp: Interpolator | None = None

    def upscaler(self) -> Upscaler:
        if self._up is None:
            kind = "x4" if (self.opt.scale == 4 or self.opt.fast) else "x2"
            self._up = Upscaler(kind, self.device, tile=self.opt.tile)
        return self._up

    def enhancer(self):
        if self._face is None:
            from .config import MODELS_DIR
            if self.opt.face_model == "codeformer":
                self._face = CodeFormerEnhancer(self.device, self.opt.strength,
                                                self.opt.fidelity)
                self._face.load(str(MODELS_DIR / "codeformer.pth"))
            else:
                self._face = FaceEnhancer(self.device, self.opt.strength)
                self._face.load(str(MODELS_DIR / "GFPGANv1.4.pth"))
        return self._face

    def colorizer(self) -> Colorizer:
        if self._color is None:
            self._color = Colorizer(self.device, large=model_ready("ddcolor_large"))
        return self._color

    def interpolator(self) -> Interpolator:
        if self._interp is None:
            self._interp = Interpolator(self.device)
        return self._interp

    def upscale(self, img: np.ndarray) -> np.ndarray:
        out = self.upscaler().upscale(img)
        if self.opt.scale == 2 and self.upscaler().scale == 4:
            h, w = out.shape[:2]
            out = cv2.resize(out, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        return out

    def enhance_frame(self, frame: np.ndarray) -> np.ndarray:
        out = frame
        if self.opt.colorize and is_gray(out):
            out = self.colorizer().colorize(out, hints=self.opt.hints)
        out = self.upscale(out)
        if self.opt.face:
            out = self.enhancer().restore(out, self.opt.strength, self.opt.face_detail)
        return out

    # --- photo -------------------------------------------------------------
    def restore_photo(self, src: Path, dst: Path | None = None,
                      html: bool = True) -> Path:
        src = Path(src)
        img = cv2.imread(str(src))
        if img is None:
            raise ValueError(f"Impossible de lire l'image: {src}")
        h, w = img.shape[:2]
        if max(h, w) > 2048:
            s = 2048 / max(h, w)
            img = cv2.resize(img, (int(round(w * s)), int(round(h * s))),
                             interpolation=cv2.INTER_AREA)
        out = self.enhance_frame(img)
        dst = Path(dst) if dst else src.with_name(src.stem + "_restored.png")
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), out)
        if html:
            write_photo_html(img, out, dst.with_suffix(".html"),
                             title=f"Revive — {src.name}",
                             subtitle=f"upscale ×{self.opt.scale}"
                                      + (" · colorisation" if self.opt.colorize else "")
                                      + (" · visages" if self.opt.face else ""))
        return dst

    # --- vidéo -------------------------------------------------------------
    def restore_video(self, src: Path, dst: Path | None = None, html: bool = True) -> Path:
        src = Path(src)
        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise ValueError(f"Impossible d'ouvrir la vidéo: {src}")
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dst = Path(dst) if dst else src.with_name(src.stem + "_restored.mp4")
        dst.parent.mkdir(parents=True, exist_ok=True)

        interp = False
        fps_out = fps_in
        if self.opt.interp_fps:
            if abs(self.opt.interp_fps - 2 * fps_in) > 1.5:
                raise ValueError(
                    f"--fps {self.opt.interp_fps} non supporté pour une source à "
                    f"{fps_in:.0f} fps (seul le doublement est géré)")
            interp, fps_out = True, self.opt.interp_fps

        with tempfile.TemporaryDirectory(prefix="revive_") as tmp:
            tmp_path = Path(tmp)
            frame_dir = tmp_path / "frames"
            frame_dir.mkdir()
            stab = Stabilizer()
            frames: list[Path] = []
            limit = self.opt.max_frames or n_total or None
            pbar = tqdm(total=limit, unit="frame", desc="traitement")
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if self.opt.max_frames and idx >= self.opt.max_frames:
                    break
                gray_src = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                out = self.enhance_frame(frame)
                out = stab.step(out, gray_src)
                path = frame_dir / f"f_{idx:06d}.png"
                cv2.imwrite(str(path), out)
                frames.append(path)
                idx += 1
                pbar.update(1)
            pbar.close()
            cap.release()
            if not frames:
                raise ValueError(f"Aucune frame lue dans {src}")

            out_dir = frame_dir
            if interp:
                out_dir = tmp_path / "interp"
                out_dir.mkdir()
                rife = self.interpolator()
                seq = 0
                for i, path in enumerate(tqdm(frames, unit="frame", desc="interpolation")):
                    a = cv2.imread(str(path))
                    cv2.imwrite(str(out_dir / f"i_{seq:06d}.png"), a)
                    seq += 1
                    if i + 1 < len(frames):
                        b = cv2.imread(str(frames[i + 1]))
                        mid = rife.interpolate(a, b, 0.5)
                        cv2.imwrite(str(out_dir / f"i_{seq:06d}.png"), mid)
                        seq += 1
                pattern = out_dir / "i_%06d.png"
            else:
                pattern = frame_dir / "f_%06d.png"

            encode_video(pattern, fps_out, src, dst)

        if html:
            write_video_html(src, dst, dst.with_suffix(".html"),
                             title=f"Revive — {src.name}",
                             subtitle=f"upscale ×{self.opt.scale}"
                                      + (" · colorisation" if self.opt.colorize else "")
                                      + (" · visages" if self.opt.face else "")
                                      + (f" · {fps_out:.0f} fps" if interp else ""))
        return dst


def _has_audio(path: Path) -> bool:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return False
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "a", "-show_entries",
         "stream=index", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True)
    return bool(proc.stdout.strip())


def encode_video(pattern: Path, fps: float, src: Path, dst: Path) -> None:
    """Encode une séquence PNG en H.264 et remet l'audio d'origine."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValueError("ffmpeg est requis pour encoder la vidéo")
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-framerate", f"{fps:.4f}",
           "-i", str(pattern)]
    has_audio = _has_audio(src)
    if has_audio:
        cmd += ["-i", str(src), "-map", "0:v:0", "-map", "1:a:0?"]
    cmd += ["-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p"]
    if has_audio:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += ["-movflags", "+faststart", str(dst)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise ValueError(f"Échec de l'encodage vidéo: {proc.stderr[:300]}")


def restore(src: Path, dst: Path | None, opt: Options, html: bool = True) -> Path:
    """Point d'entrée : choisit photo ou vidéo selon l'extension."""
    src = Path(src)
    restorer = Restorer(opt)
    if src.suffix.lower() in VIDEO_EXT:
        return restorer.restore_video(src, dst, html=html)
    if src.suffix.lower() in IMAGE_EXT:
        return restorer.restore_photo(src, dst, html=html)
    raise ValueError(f"Extension non supportée: {src.suffix}")
