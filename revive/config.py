"""Configuration : chemins, modèles, valeurs par défaut."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "assets"
YUNET_PATH = ASSETS_DIR / "face_detection_yunet_2023mar.onnx"

MODEL_SPECS = {
    "realesrgan_x2plus": {
        "file": "RealESRGAN_x2plus.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/"
               "RealESRGAN_x2plus.pth",
        "sha256": "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
        "license": "BSD-3-Clause",
    },
    "realesr_general_x4v3": {
        "file": "realesr-general-x4v3.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/"
               "realesr-general-x4v3.pth",
        "sha256": "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
        "license": "BSD-3-Clause",
    },
    "gfpgan_v1.4": {
        "file": "GFPGANv1.4.pth",
        "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/"
               "GFPGANv1.4.pth",
        "sha256": "e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad",
        "license": "Apache-2.0",
    },
    "codeformer": {
        "file": "codeformer.pth",
        "url": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/"
               "codeformer.pth",
        "sha256": "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7",
        "license": "S-Lab 1.0 (non commercial)",
    },
    "ddcolor_tiny": {
        "file": "ddcolor_tiny.bin",
        "url": "https://huggingface.co/piddnad/ddcolor_paper_tiny/resolve/main/"
               "pytorch_model.bin",
        "sha256": "8a1277bc90a1bfbb6d2d83933a9a6bc821931879ca93e26e4fcec12165d41fce",
        "license": "Apache-2.0",
    },
    "ddcolor_large": {
        "file": "ddcolor_large.bin",
        "url": "https://huggingface.co/piddnad/ddcolor_paper/resolve/main/"
               "pytorch_model.bin",
        "sha256": "5c77db8292398a2ec1397003f0a90266c28e97b013515d5e9a32e73a4c54a67d",
        "license": "Apache-2.0",
    },
    "rife": {
        "file": "rife_flownet.pkl",
        "url": "https://huggingface.co/MonsterMMORPG/Practical-RIFE/resolve/main/"
               "train_log/flownet.pkl",
        "sha256": "6615790efd627772917205db291f51cd392528a157ecbb2ecaeec3bff8eb6de2",
        "license": "MIT",
    },
}

# Visage : template FFHQ 512 (yeux, nez, coins de bouche) pour l'alignement.
FFHQ_TEMPLATE = [
    [192.98138, 239.94708], [318.90277, 240.19360], [256.63416, 314.01935],
    [201.26117, 371.41116], [313.08905, 371.65823],
]

DEFAULTS = {
    "device": "auto",
    "scale": 2,
    "face": True,
    "colorize": False,
    "interp_fps": 0,
    "fast": False,
    "tile": 256,
}
