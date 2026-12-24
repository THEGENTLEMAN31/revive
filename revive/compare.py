"""Comparateur avant/après : page HTML autonome avec curseur glissant."""
import base64
from pathlib import Path

import cv2
import numpy as np

_CSS = """
*{box-sizing:border-box}body{margin:0;background:#0f1115;color:#e9edf2;
font-family:ui-sans-serif,system-ui,-apple-system,'Segoe UI',sans-serif}
header{padding:22px 28px 8px}h1{margin:0;font-size:20px;font-weight:600}
p.sub{margin:6px 0 0;color:#8b96a5;font-size:13px}
main{padding:18px 28px 34px}
.stage{position:relative;width:100%;max-width:1180px;border-radius:14px;overflow:hidden;
background:#000;user-select:none;touch-action:none;cursor:ew-resize;
box-shadow:0 18px 50px rgba(0,0,0,.45)}
.stage img{display:block;width:100%;height:auto;pointer-events:none}
.after{position:absolute;inset:0;overflow:hidden}
.after img{position:absolute;top:0;left:0;width:100%;height:100%;object-fit:fill}
.bar{position:absolute;top:0;bottom:0;width:2px;background:#fff;box-shadow:0 0 12px rgba(0,0,0,.6)}
.knob{position:absolute;top:50%;width:34px;height:34px;margin:-17px 0 0 -17px;border-radius:50%;
background:#fff;color:#111;display:grid;place-items:center;font-size:14px;font-weight:700;
box-shadow:0 4px 18px rgba(0,0,0,.5)}
.tag{position:absolute;top:14px;padding:5px 11px;border-radius:999px;background:rgba(0,0,0,.55);
font-size:12px;letter-spacing:.02em;backdrop-filter:blur(6px)}
.tag.l{left:14px}.tag.r{right:14px}
.videos{display:grid;grid-template-columns:1fr 1fr;gap:18px;max-width:1180px}
.videos figure{margin:0}.videos video{width:100%;border-radius:12px;display:block;background:#000}
.videos figcaption{margin-top:8px;color:#8b96a5;font-size:13px}
footer{padding:0 28px 26px;color:#6f7a88;font-size:12px}
"""

_JS = """
const stage=document.getElementById('stage'),after=document.getElementById('after'),
bar=document.getElementById('bar'),knob=document.getElementById('knob');
function set(p){p=Math.max(0,Math.min(100,p));after.style.width=p+'%';
bar.style.left=p+'%';knob.style.left=p+'%';}
function fromEvent(e){const r=stage.getBoundingClientRect();
const x=(e.touches?e.touches[0].clientX:e.clientX)-r.left;
set(100*x/r.width);}
stage.addEventListener('pointerdown',e=>{stage.setPointerCapture(e.pointerId);fromEvent(e);});
stage.addEventListener('pointermove',e=>{if(e.buttons)fromEvent(e);});
set(50);
"""


def _b64_image(img: np.ndarray, quality: int = 90, max_side: int = 1600) -> str:
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        img = cv2.resize(img, (int(round(w * s)), int(round(h * s))),
                         interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Encodage JPEG impossible")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def write_photo_html(before: np.ndarray, after: np.ndarray, out_html: Path,
                     title: str = "Revive — avant / après",
                     subtitle: str = "") -> Path:
    """Page autonome (images encodées en base64) avec curseur avant/après."""
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    h, w = after.shape[:2]
    html = f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><title>{title}</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>{_CSS}</style></head>
<body><header><h1>{title}</h1><p class="sub">{subtitle}</p></header>
<main><div class="stage" id="stage" style="aspect-ratio:{w}/{h}">
<img alt="avant" src="data:image/jpeg;base64,{_b64_image(before)}">
<div class="after" id="after"><img alt="après" src="data:image/jpeg;base64,{_b64_image(after)}"></div>
<div class="tag l">AVANT</div><div class="tag r">APRÈS</div>
<div class="bar" id="bar"><div class="knob" id="knob">⇔</div></div>
</div></main><footer>Glissez la poignée pour comparer.</footer>
<script>{_JS}</script></body></html>"""
    out_html.write_text(html, encoding="utf-8")
    return out_html


def write_video_html(before: Path, after: Path, out_html: Path,
                     title: str = "Revive — avant / après",
                     subtitle: str = "") -> Path:
    """Page avec deux lecteurs vidéo côte à côte (fichiers relatifs)."""
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    b, a = Path(before).name, Path(after).name
    html = f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><title>{title}</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>{_CSS}</style></head>
<body><header><h1>{title}</h1><p class="sub">{subtitle}</p></header>
<main><div class="videos">
<figure><video src="{b}" controls loop muted playsinline></video><figcaption>AVANT</figcaption></figure>
<figure><video src="{a}" controls loop playsinline></video><figcaption>APRÈS</figcaption></figure>
</div></main></body></html>"""
    out_html.write_text(html, encoding="utf-8")
    return out_html
