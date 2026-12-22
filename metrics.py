"""Benchmark RGB conversions and per-image metrics."""
import numpy as np
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def process_rgb(image_tensor, dataset_name="new_multi"):
    """Convert a normalized CHW prediction to the original 8-bit RGB export."""
    if image_tensor.ndim != 3 or image_tensor.shape[0] != 3:
        raise ValueError("Expected a CHW RGB image")
    rgb = image_tensor.detach().cpu().float().permute(1, 2, 0).numpy() * 0.5 + 0.5
    if not np.isfinite(rgb).all():
        raise ValueError("Non-finite image values")
    if dataset_name == "new_multi":
        rgb = np.clip(rgb * 10000.0, 0, 2000)
        rgb -= rgb.min()
        peak = rgb.max()
        rgb = rgb / peak if peak else np.ones_like(rgb)
    elif dataset_name == "old_multi":
        rgb = np.clip(rgb, 0, 1)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    return (rgb * 255).astype(np.uint8)


def reference_rgb(tensor, dataset, legacy=False):
    """Keep decoded JPEG values by default. Legacy Old exports truncated them."""
    if legacy and dataset != "old_multi":
        raise ValueError("Legacy JPEG export applies only to Old")
    if dataset == "old_multi" and not legacy:
        rgb = ((tensor.detach().cpu() * 0.5 + 0.5) * 255).round().clamp(0, 255)
        return rgb.byte().permute(1, 2, 0).numpy()
    return process_rgb(tensor, dataset)


def mae(output, target):
    return F.l1_loss(output, target).item()


def calculate_sam_rgb(gt_rgb, pred_rgb):
    """Mean RGB spectral angle (degrees) over pixels with two nonzero vectors."""
    if gt_rgb.shape != pred_rgb.shape or gt_rgb.shape[-1] != 3:
        raise ValueError("Expected two aligned RGB images")
    gt = gt_rgb.astype(np.float32).reshape(-1, 3)
    pred = pred_rgb.astype(np.float32).reshape(-1, 3)
    a, b = np.linalg.norm(gt, axis=1), np.linalg.norm(pred, axis=1)
    valid = (a > 1e-6) & (b > 1e-6)
    if not valid.any():
        return float("nan")
    cosine = np.sum(gt * pred, axis=1)[valid] / (a[valid] * b[valid])
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))).mean())


def psnr_skimage(gt, pred):
    return peak_signal_noise_ratio(gt, pred, data_range=255)


def ssim_skimage(gt, pred):
    return structural_similarity(gt, pred, data_range=255, channel_axis=-1)
