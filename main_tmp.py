"""Train TemporalMambaFusionNet on Sen2_MTC_Old or Sen2_MTC_New."""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from loss import MultiLoss
from metrics import calculate_sam_rgb, process_rgb, psnr_skimage, reference_rgb, ssim_skimage
from setup_utils import create_dataloaders, load_model
from training_utils import create_optimizer, create_scheduler, save_model, save_preview


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("old_multi", "new_multi"), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path, required=True, help="Output directory for this run")
    parser.add_argument("--split-dir", type=Path, help="Override the New tile lists")
    parser.add_argument("--pretrained", type=Path, help="Initialize weights from an RGB state_dict")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--valid-interval", type=int, help="Validation frequency in epochs (Old 10, New 1)")
    args = parser.parse_args()
    if args.valid_interval is None:
        args.valid_interval = 10 if args.dataset == "old_multi" else 1
    if min(args.epochs, args.batch_size, args.valid_interval) < 1 or args.num_workers < 0:
        parser.error("epochs, batch size and validation interval must be positive, num-workers nonnegative")
    if args.split_dir is not None and args.dataset != "new_multi":
        parser.error("--split-dir applies only to new_multi")
    return args


def train_epoch(model, loader, optimizer, loss_fn, device, epoch, writer):
    model.train()
    totals = defaultdict(float)
    count = 0
    for step, batch in enumerate(tqdm(loader, desc=f"Train {epoch}", leave=False)):
        inputs = batch["cond_image"].to(device)
        targets = batch["gt_image"].to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs, _, _ = model(inputs)
        loss, parts = loss_fn(outputs, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}, batch {step}")
        loss.backward()
        optimizer.step()

        count += len(targets)
        parts["train_loss"] = loss.item()
        for name, value in parts.items():
            totals[name] += value * len(targets)
            if step % 10 == 0:
                writer.add_scalar(f"Batch/{name}", value, (epoch - 1) * len(loader) + step)
    return {name: value / count for name, value in totals.items()}


@torch.no_grad()
def validate_model(model, loader, loss_fn, args, epoch, writer):
    model.eval()
    totals = defaultdict(float)
    count = 0
    valid_angles = []
    for step, batch in enumerate(tqdm(loader, desc="Validation", leave=False)):
        inputs = batch["cond_image"].to(args.device)
        targets = batch["gt_image"].to(args.device)
        outputs, suppression, _ = model(inputs)
        loss, parts = loss_fn(outputs, targets)
        mse = F.mse_loss(outputs, targets)
        if not torch.isfinite(loss) or not torch.isfinite(mse):
            raise FloatingPointError(f"Non-finite validation score at epoch {epoch}, batch {step}")

        # Weight the final partial batch by its actual sample count.
        parts.update(loss=loss.item(), mse=mse.item(), mae=F.l1_loss(outputs, targets).item())
        for name, value in parts.items():
            totals[name] += value * len(targets)
        count += len(targets)

        for output, target in zip(outputs.cpu(), targets.cpu()):
            pred = process_rgb(output, args.dataset)
            gt = reference_rgb(target, args.dataset)
            totals["psnr"] += psnr_skimage(gt, pred)
            totals["ssim"] += ssim_skimage(gt, pred)
            angle = calculate_sam_rgb(gt, pred)
            if np.isfinite(angle):
                valid_angles.append(angle)
        if step == 0:
            save_preview(inputs, outputs, targets, suppression, epoch, args.save_dir, writer)
    scores = {f"val_{name}": value / count for name, value in totals.items()}
    scores["val_sam"] = float(np.mean(valid_angles)) if valid_angles else float("nan")
    return scores


def main():
    args = parse_args()
    torch.manual_seed(2025)
    np.random.seed(2025)
    random.seed(2025)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    train, val = create_dataloaders(args)
    print(f"Training groups: {len(train.dataset)}, validation groups: {len(val.dataset)}")
    model = load_model(args.pretrained, args.device, args.dataset)
    optimizer = create_optimizer(model)
    scheduler = create_scheduler(optimizer, args.epochs)
    loss_fn = MultiLoss(args.device, alpha=0, gamma=0, delta=1)
    best_mse = float("inf")
    args.save_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.save_dir / "train_logs.csv"
    table = None
    with SummaryWriter(str(args.save_dir / "runs")) as writer, log_path.open("w", newline="") as log:
        for epoch in range(1, args.epochs + 1):
            writer.add_scalar("Learning rate", scheduler.get_last_lr()[0], epoch)
            stats = train_epoch(model, train, optimizer, loss_fn, args.device, epoch, writer)
            scheduler.step()
            for name, value in stats.items():
                writer.add_scalar(f"Train/{name}", value, epoch)
            print(f"Epoch {epoch}/{args.epochs}  loss {stats['train_loss']:.5f}")

            if epoch % args.valid_interval and epoch != args.epochs:
                continue
            scores = validate_model(model, val, loss_fn, args, epoch, writer)
            for name, value in scores.items():
                writer.add_scalar(f"Validation/{name}", value, epoch)
            best_mse = save_model(model, epoch, args.save_dir, scores["val_mse"], best_mse)
            if table is None:
                table = csv.DictWriter(log, fieldnames=["epoch", *stats, *scores])
                table.writeheader()
            table.writerow({"epoch": epoch, **stats, **scores})
            log.flush()
            print(f"Validation MSE {scores['val_mse']:.6f}  best {best_mse:.6f}  "
                  f"PSNR {scores['val_psnr']:.3f} dB  SSIM {scores['val_ssim']:.4f}")


if __name__ == "__main__":
    main()
