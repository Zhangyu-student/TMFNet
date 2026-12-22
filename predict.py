"""TMFNet inference on one aligned triplet or a paired benchmark split."""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from PIL import Image

from dataset import DATASETS, load_split, read_triplet
from metrics import process_rgb, reference_rgb
from setup_utils import load_model


def default_checkpoint(dataset):
    name = "TMFNet_old.pth" if dataset == "old_multi" else "TMFNet_new.pth"
    return Path(__file__).resolve().parent / "pretrained" / name


def _output_directory(directory):
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Choose an empty output directory instead of {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


@torch.inference_mode()
def restore(model, frames, device):
    out, maps, _ = model(frames.to(device))
    if out.shape != frames[:, 0].shape or len(maps) != 3:
        raise ValueError("Unexpected TMFNet output shape")
    if not all(torch.isfinite(x).all() for x in [out, *maps]):
        raise FloatingPointError("Non-finite model output")
    return out.cpu(), [m.cpu() for m in maps]


def _save_attention(maps, index, folder, stem):
    folder.mkdir(exist_ok=True)
    for t, layer in enumerate(maps):
        pixels = (255 * layer[index, 0].clamp(0, 1)).round().byte().numpy()
        Image.fromarray(pixels).save(folder / f"{stem}_{t}.png")


def predict_one(dataset, paths, output, checkpoint, device, save_attention=False):
    frames = read_triplet(paths, dataset).unsqueeze(0)
    model = load_model(checkpoint, device, dataset).eval()
    out, maps = restore(model, frames, device)
    directory = _output_directory(output)
    dest = directory / "prediction.png"
    Image.fromarray(process_rgb(out[0], dataset)).save(dest)
    if save_attention:
        _save_attention(maps, 0, directory / "attention", "suppression")
    print(f"Saved {dest}")
    return dest


def evaluate_split(dataset, data_root, output, checkpoint, device, *, split_dir=None,
                   batch_size=1, save_attention=False, perceptual=False, legacy=False):
    from eval import evaluate

    if legacy and dataset != "old_multi":
        raise ValueError("Legacy JPEG export applies only to Old")
    samples = load_split(dataset, data_root, "test", split_dir=split_dir)
    loader = DataLoader(samples, batch_size=batch_size, shuffle=False)
    model = load_model(checkpoint, device, dataset).eval()
    directory = _output_directory(output)
    pred_dir, gt_dir = directory / "fid_generated", directory / "fid_real"
    pred_dir.mkdir()
    gt_dir.mkdir()
    for batch in loader:
        out, maps = restore(model, batch["cond_image"], device)
        for i, filename in enumerate(batch["path"]):
            name = Path(filename).name
            pred = process_rgb(out[i], dataset)
            gt = reference_rgb(batch["gt_image"][i], dataset, legacy)
            Image.fromarray(pred).save(pred_dir / name)
            Image.fromarray(gt).save(gt_dir / name)
            if save_attention:
                _save_attention(maps, i, directory / "attention", Path(name).stem)

    protocol = "legacy JPEG truncation" if legacy else ("decoded JPEG" if dataset == "old_multi"
                                                        else "per-image RGB stretch")
    (directory / "protocol.txt").write_text(
        f"dataset={dataset}\ncheckpoint={Path(checkpoint).name}\nreference={protocol}\n"
        f"readout={'middle' if dataset == 'old_multi' else 'mean'}\n", encoding="utf-8")
    print(f"Evaluating {len(samples)} groups with {protocol}")
    return evaluate(gt_dir, pred_dir, directory / "metrics", device=device, perceptual=perceptual)


def main(dataset=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if dataset is None:
        parser.add_argument("--dataset", choices=DATASETS, required=True)
    else:
        parser.set_defaults(dataset=dataset)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--inputs", nargs=3, type=Path, metavar=("T0", "T1", "T2"))
    source.add_argument("--data-root", type=Path, help="Evaluate a paired test split")
    parser.add_argument("--checkpoint", type=Path, help="Defaults to the bundled model for the dataset")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--split-dir", type=Path, help="Custom New tile lists for paired evaluation")
    parser.add_argument("--save-attention", action="store_true", help="Save three grayscale suppression maps")
    parser.add_argument("--perceptual", action="store_true", help="Also compute AlexNet LPIPS and Clean-FID")
    parser.add_argument("--legacy-old-reference", action="store_true",
                        help="Evaluate every metric against the original truncated Old reference PNGs")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if args.inputs and (args.perceptual or args.split_dir or args.legacy_old_reference):
        parser.error("Evaluation options require --data-root")
    if args.legacy_old_reference and args.dataset != "old_multi":
        parser.error("--legacy-old-reference only applies to old_multi")
    checkpoint = args.checkpoint or default_checkpoint(args.dataset)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.inputs:
        predict_one(args.dataset, args.inputs, args.output, checkpoint, args.device, args.save_attention)
    else:
        evaluate_split(args.dataset, args.data_root, args.output, checkpoint, args.device,
                       split_dir=args.split_dir, batch_size=args.batch_size,
                       save_attention=args.save_attention, perceptual=args.perceptual,
                       legacy=args.legacy_old_reference)


if __name__ == "__main__":
    main()
