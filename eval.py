"""Evaluate two directories of paired RGB PNGs using the same reference for all metrics."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from metrics import calculate_sam_rgb, psnr_skimage, ssim_skimage


def _pngs(folder):
    files = {}
    for path in Path(folder).iterdir():
        if not path.is_file() or path.suffix.lower() != ".png":
            raise ValueError(f"Expected a directory containing only PNG files, found {path}")
        files[path.name] = path
    if not files:
        raise ValueError(f"No PNG files in {folder}")
    return files


def _read(path):
    with Image.open(path) as image:
        if image.mode != "RGB":
            raise ValueError(f"Expected an 8-bit RGB PNG at {path}")
        return np.array(image)


def _lpips_input(rgb, device):
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device).float() / 127.5 - 1.0


def evaluate(gt_dir, pred_dir, output_dir="evaluation_results", lpips_net="alex",
             workers=0, use_cpu=False, *, perceptual=True, device=None):
    """Compute per-image scores and optionally LPIPS and folder-level Clean-FID."""
    gt_files, pred_files = _pngs(gt_dir), _pngs(pred_dir)
    if gt_files.keys() != pred_files.keys():
        missing = sorted(gt_files.keys() - pred_files.keys())
        extra = sorted(pred_files.keys() - gt_files.keys())
        raise ValueError(f"Unpaired files. Missing predictions: {missing[:3]}, extra: {extra[:3]}")
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose a fresh metrics directory instead of {out}")
    out.mkdir(exist_ok=True, parents=True)
    device = device or ("cpu" if use_cpu or not torch.cuda.is_available() else "cuda")
    if perceptual:
        from lpips import LPIPS
        from cleanfid import fid
        net = LPIPS(net=lpips_net).to(device).eval()
    rows = []
    for name in sorted(gt_files):
        gt, pred = _read(gt_files[name]), _read(pred_files[name])
        if gt.shape != pred.shape:
            raise ValueError(f"Spatial dimensions differ for {name}")
        row = dict(filename=name, psnr=psnr_skimage(gt, pred),
                   ssim=ssim_skimage(gt, pred), sam=calculate_sam_rgb(gt, pred))
        if perceptual:
            with torch.no_grad():
                row["lpips"] = net(_lpips_input(gt, device), _lpips_input(pred, device)).item()
        rows.append(row)
    with (out / "detailed_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {"count": len(rows)}
    for key in list(rows[0])[1:]:
        values = np.array([r[key] for r in rows])
        if key == "sam":
            values = values[np.isfinite(values)]
        summary[key] = float(values.mean()) if len(values) else float("nan")
    if perceptual:
        del net
        summary["fid"] = float(fid.compute_fid(str(gt_dir), str(pred_dir), mode="clean",
                                               device=device, num_workers=workers))
    text = "\n".join(f"{k}: {v}" for k, v in summary.items())
    (out / "summary_metrics.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-dir", required=True, type=Path)
    parser.add_argument("--pred-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--perceptual", action="store_true", help="Also compute AlexNet LPIPS and Clean-FID")
    args = parser.parse_args()
    evaluate(args.gt_dir, args.pred_dir, args.output, device=args.device, perceptual=args.perceptual)
