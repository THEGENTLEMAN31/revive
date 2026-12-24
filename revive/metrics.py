"""Métriques d'évaluation : PSNR, SSIM, LPIPS, colorimétrie."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _to_tensor(img: np.ndarray) -> torch.Tensor:
    """BGR uint8 -> tensor (1,3,H,W) float32 dans [0,1]."""
    x = torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1])).permute(2, 0, 1)
    return x.float().unsqueeze(0) / 255.0


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse <= 1e-9:
        return 99.0
    return float(10.0 * np.log10(255.0 ** 2 / mse))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM moyen, fenêtre gaussienne 11x11 (implémentation torch)."""
    x = _to_tensor(a)
    y = _to_tensor(b)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    kernel = gaussian_window(11, 1.5, 3).to(x.device)
    mu_x = F.conv2d(x, kernel, padding=5, groups=3)
    mu_y = F.conv2d(y, kernel, padding=5, groups=3)
    sx2 = F.conv2d(x * x, kernel, padding=5, groups=3) - mu_x ** 2
    sy2 = F.conv2d(y * y, kernel, padding=5, groups=3) - mu_y ** 2
    sxy = F.conv2d(x * y, kernel, padding=5, groups=3) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sx2 + sy2 + c2))
    return float(s.mean().item())


def gaussian_window(window_size: int, sigma: float, channels: int) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kern = (g[:, None] * g[None, :]).expand(channels, 1, window_size, window_size)
    return kern.contiguous()


_LPIPS = None


def lpips_distance(a: np.ndarray, b: np.ndarray, device: str = "cpu") -> float:
    """LPIPS (AlexNet) ; plus bas = plus proche perceptuellement."""
    global _LPIPS
    import lpips
    if _LPIPS is None:
        _LPIPS = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    x = _to_tensor(a).to(device) * 2.0 - 1.0
    y = _to_tensor(b).to(device) * 2.0 - 1.0
    with torch.no_grad():
        return float(_LPIPS(x, y).item())


def colorfulness(img: np.ndarray) -> float:
    """Indice de colorfulness de Hasler & Süsstrunk."""
    b, g, r = (img[:, :, i].astype(np.float32) for i in range(3))
    rg = r - g
    yb = 0.5 * (r + g) - b
    std = np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2)
    mean = np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)
    return float(std + 0.3 * mean)


def chroma_delta_e(a: np.ndarray, b: np.ndarray) -> float:
    """Écart moyen des canaux a/b (Lab) entre deux images BGR, en unités Lab."""
    la = cv2.cvtColor(a.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    lb = cv2.cvtColor(b.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    d = np.sqrt((la[:, :, 1] - lb[:, :, 1]) ** 2 + (la[:, :, 2] - lb[:, :, 2]) ** 2)
    return float(d.mean())
