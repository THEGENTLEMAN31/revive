"""Télécharge et vérifie les poids des modèles (dossier models/, ignoré par git)."""
import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from revive.config import MODEL_SPECS, MODELS_DIR

REQUIRED = ["realesrgan_x2plus", "realesr_general_x4v3", "codeformer",
            "ddcolor_large", "rife"]
OPTIONAL = ["gfpgan_v1.4", "ddcolor_tiny"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(key: str, spec: dict) -> None:
    dst = MODELS_DIR / spec["file"]
    if dst.exists() and sha256(dst) == spec["sha256"]:
        print(f"[OK] {key:22s} déjà présent et vérifié")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[..] {key:22s} téléchargement…")
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(spec["url"], headers={"User-Agent": "revive/0.1"})
    with urllib.request.urlopen(req, timeout=600) as r, tmp.open("wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    got = sha256(tmp)
    if got != spec["sha256"]:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"SHA-256 invalide pour {key}: {got}")
    tmp.replace(dst)
    print(f"[OK] {key:22s} -> {dst} ({dst.stat().st_size / 1e6:.1f} Mo)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Télécharge les poids de Revive.")
    ap.add_argument("--only", nargs="*", default=None, help="Clés à télécharger")
    ap.add_argument("--all", action="store_true",
                    help="Télécharger aussi les modèles optionnels (GFPGAN, DDColor tiny)")
    args = ap.parse_args()
    keys = args.only or (list(MODEL_SPECS) if args.all else REQUIRED)
    for k in keys:
        if k not in MODEL_SPECS:
            raise SystemExit(f"Modèle inconnu: {k}")
        download(k, MODEL_SPECS[k])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
