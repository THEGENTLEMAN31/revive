"""Interface en ligne de commande de Revive."""
import argparse
import sys
from pathlib import Path

from . import __version__
from .config import MODEL_SPECS
from .models import model_ready
from .pipeline import Options, restore


def ensure_models(opt: Options) -> None:
    """Vérifie que les poids requis sont présents avant de lancer le pipeline."""
    needed = ["realesr_general_x4v3"] if (opt.scale == 4 or opt.fast) \
        else ["realesrgan_x2plus"]
    if opt.face:
        needed.append("codeformer" if opt.face_model == "codeformer" else "gfpgan_v1.4")
    if opt.colorize:
        needed.append("ddcolor_tiny")
    if opt.interp_fps:
        needed.append("rife")
    missing = [k for k in needed if not model_ready(k)]
    if missing:
        raise ValueError(
            "Modèles manquants: " + ", ".join(f"{k} ({MODEL_SPECS[k]['file']})"
                                             for k in missing)
            + ". Lancez: python scripts/fetch_models.py")


def _common(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--out", default=None, help="Fichier de sortie")
    ap.add_argument("--scale", type=int, choices=[2, 4], default=2)
    ap.add_argument("--fast", action="store_true", help="Upscale rapide (realesr-general)")
    ap.add_argument("--no-face", action="store_true", help="Ne pas restaurer les visages")
    ap.add_argument("--face-strength", type=float, default=0.6,
                    help="Force du collage visage, 0..1 (défaut 0.6)")
    ap.add_argument("--face-detail", type=float, default=0.8,
                    help="Réinjection des détails de peau du crop d'origine, 0..1 (défaut 0.8)")
    ap.add_argument("--face-model", choices=["codeformer", "gfpgan"], default="codeformer",
                    help="Modèle de restauration de visage (défaut codeformer)")
    ap.add_argument("--fidelity", type=float, default=0.8,
                    help="CodeFormer : fidélité 0..1 (1 = garde rides/identité, défaut 0.8)")
    ap.add_argument("--colorize", action="store_true",
                    help="Coloriser si l'image est en noir et blanc")
    ap.add_argument("--hint", action="append", default=[], metavar="X,Y,COULEUR",
                    help="Indice de couleur (pinceau), répétable : ex. 640,360,#cc1111 "
                         "ou 320,200,rouge")
    ap.add_argument("--no-html", action="store_true",
                    help="Ne pas générer le comparateur avant/après")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="revive", description="Restauration IA de photos et vidéos anciennes.")
    ap.add_argument("--version", action="version", version=f"revive {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ph = sub.add_parser("photo", help="Restaurer une photo")
    ph.add_argument("src", type=str)
    _common(ph)

    vd = sub.add_parser("video", help="Restaurer une vidéo")
    vd.add_argument("src", type=str)
    _common(vd)
    vd.add_argument("--fps", type=int, default=0,
                    help="Double la cadence (ex: 60 pour une source à 30 fps)")
    vd.add_argument("--max-frames", type=int, default=None,
                    help="Limiter le nombre de frames traitées")

    bn = sub.add_parser("bench", help="Mesurer le banc synthétique")
    bn.add_argument("--out", default=None, help="Rapport JSON")
    bn.add_argument("--quick", action="store_true")
    bn.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return ap


def _options(args: argparse.Namespace) -> Options:
    from .hints import parse_hint
    return Options(device=args.device, scale=args.scale, fast=args.fast,
                   face=not args.no_face, strength=args.face_strength,
                   face_detail=args.face_detail, face_model=getattr(args, "face_model", "codeformer"),
                   fidelity=getattr(args, "fidelity", 0.8),
                   colorize=args.colorize, interp_fps=getattr(args, "fps", 0),
                   max_frames=getattr(args, "max_frames", None),
                   hints=[parse_hint(h) for h in getattr(args, "hint", [])])


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "bench":
            from .bench import run_bench
            report = run_bench(device=args.device, quick=args.quick,
                               out=Path(args.out) if args.out else None)
            print(report["table"])
            return 0
        opt = _options(args)
        ensure_models(opt)
        dst = restore(Path(args.src), Path(args.out) if args.out else None, opt,
                      html=not args.no_html)
        print(f"[OK] {dst}")
        return 0
    except ValueError as exc:
        print(f"Erreur: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
