"""TMFNet construction shared by training and inference."""
import hashlib
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from models.TMFNet import TemporalMambaFusionNet


RELEASED_DATASETS = {
    "92f7c20d349d21a46f040e7b68cfb333ee1911619387e960f45284fc78e28932": "old_multi",
    "ba1bcc6a34971096415ec9a434385715b69b41b84178ab50f36bee72910f015a": "new_multi",
}


def load_model(checkpoint, device, dataset):
    """Build the dataset-specific readout, which is not stored in a state_dict."""
    if dataset not in {"old_multi", "new_multi"}:
        raise ValueError(f"Unknown dataset: {dataset}")
    model = TemporalMambaFusionNet(
        input_nc=3, output_nc=3, base=48, use_target_token=(dataset == "old_multi")
    )
    if checkpoint is not None:
        # Both released files have identical tensor shapes. Recognize them after a rename.
        digest = hashlib.sha256()
        with Path(checkpoint).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
            expected = RELEASED_DATASETS.get(digest.hexdigest())
            if expected is not None and expected != dataset:
                raise ValueError(f"This released checkpoint requires --dataset {expected}")
            stream.seek(0)
            state = torch.load(stream, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    return model.to(device)


def create_dataloaders(args):
    """Only training and validation images participate in training runs."""
    from dataset import load_split

    train = load_split(args.dataset, args.data_root, "train", split_dir=args.split_dir)
    val = load_split(args.dataset, args.data_root, "val", split_dir=args.split_dir)
    if not len(train) or not len(val):
        raise ValueError("Both training and validation splits must contain samples")
    options = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=torch.device(args.device).type == "cuda",
    )
    return (
        DataLoader(train, shuffle=True, persistent_workers=args.num_workers > 0, **options),
        DataLoader(val, shuffle=False, **options),
    )
