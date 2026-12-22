"""Aligned RGB triplets and clear references for the two TMFNet benchmarks."""
from pathlib import Path

import numpy as np
from PIL import Image
import tifffile
import torch
from torch.utils.data import Dataset, random_split

SPLITS = Path(__file__).resolve().parent / "splits"
NEW_TILES = SPLITS / "sen2_mtc_new"
MODES = ("train", "val", "test")
DATASETS = ("old_multi", "new_multi")


def read_frame(path, dataset):
    """Return a contiguous, normalized [3, H, W] tensor in RGB order."""
    if dataset == "old_multi":
        with Image.open(path) as im:
            rgb = np.array(im.convert("RGB"), dtype=np.float32) / 255.0
    elif dataset == "new_multi":
        data = tifffile.imread(path)
        if data.ndim != 3 or data.shape[-1] not in (3, 4):
            raise ValueError(f"Expected an HWC TIFF with 3 or 4 bands at {path}, got {data.shape}")
        rgb = data[..., :3].astype(np.float32) / 10000.0
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    if not np.isfinite(rgb).all():
        raise ValueError(f"Non-finite input in {path}")
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous().sub_(0.5).div_(0.5)


def read_triplet(paths, dataset):
    if len(paths) != 3:
        raise ValueError("Provide three aligned observations in temporal order")
    frames = [read_frame(p, dataset) for p in paths]
    height, width = frames[0].shape[-2:]
    if any(x.shape != frames[0].shape for x in frames) or height % 4 or width % 4:
        raise ValueError("All frames must have the same size with dimensions divisible by four")
    return torch.stack(frames)


def _new_tiles(folder):
    splits = {}
    seen = set()
    for split in MODES:
        file = Path(folder) / f"{split}.txt"
        tiles = file.read_text(encoding="utf-8-sig").split()
        if not tiles or any(not tile.replace("_", "").replace("-", "").isalnum() for tile in tiles):
            raise ValueError(f"Expected tile identifiers in {file}")
        if len(set(tiles)) != len(tiles) or seen.intersection(tiles):
            raise ValueError(f"Duplicate or overlapping tile IDs in {file}")
        seen.update(tiles)
        splits[split] = tiles
    return splits


class _Triplets(Dataset):
    def __init__(self, dataset, samples, augment=False):
        self.dataset_name = dataset
        self.samples = samples
        self.augment = augment
        if not samples:
            raise ValueError(f"No {dataset} samples found. Check the dataset root and split.")
        names = [ref.stem for _, ref in samples]
        if len(set(names)) != len(names):
            raise ValueError("Each sample needs a unique target filename")
        for frames, ref in samples:
            for path in (*frames, ref):
                if not path.is_file():
                    raise FileNotFoundError(path)
        if augment:
            self.rotations = np.random.randint(0, 4, len(samples))
            self.flips = np.random.randint(0, 3, len(samples))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        paths, target = self.samples[index]
        images = read_triplet(paths, self.dataset_name)
        gt = read_frame(target, self.dataset_name)
        if gt.shape != images[0].shape:
            raise ValueError(f"Target size mismatch at {target}")
        if self.augment:
            # All frames and the reference receive the same spatial transform.
            group = torch.cat((images, gt.unsqueeze(0)))
            axis = int(self.flips[index])
            if axis:
                group = group.flip(axis + 1)
            group = torch.rot90(group, int(self.rotations[index]), (-2, -1))
            images, gt = group[:3], group[3]
        return {"cond_image": images, "gt_image": gt, "path": target.stem + ".png"}


class MultipleDataset(_Triplets):
    """Sen2_MTC_Old. Match each JPEG triplet to its target by filename."""
    def __init__(self, data_root, band=3):
        if band != 3:
            raise ValueError("Released TMFNet checkpoints use RGB inputs")
        root = Path(data_root)
        if (root / "multipleImage").is_dir():
            root = root / "multipleImage"
        targets = sorted((root / "clear").glob("*.jpg"), key=lambda p: p.name)
        samples = [([root / "cloudy" / f"{p.stem}_{t}.jpg" for t in range(3)], p)
                   for p in targets]
        super().__init__("old_multi", samples)


class Sen2_MTC_New_Multi(_Triplets):
    """Sen2_MTC_New. Split lists identify tiles, not individual patches."""
    def __init__(self, data_root, mode="train", split_dir=None):
        if mode not in MODES:
            raise ValueError(f"Invalid split: {mode}")
        self.mode = mode
        self.tile_list = _new_tiles(split_dir or NEW_TILES)[mode]
        samples = []
        for tile in self.tile_list:
            folder = Path(data_root) / "Sen2_MTC" / tile
            targets = sorted((folder / "cloudless").glob("*.tif"), key=lambda p: p.name)
            if not targets:
                raise FileNotFoundError(f"No clear references in {folder / 'cloudless'}")
            for target in targets:
                paths = [folder / "cloud" / f"{target.stem}_{i}.tif" for i in range(3)]
                samples.append((paths, target))
        super().__init__("new_multi", samples, augment=mode == "train")


def load_split(dataset, data_root, split, split_dir=None):
    """Select a benchmark partition. Only the New training partition is augmented."""
    if split not in MODES:
        raise ValueError(f"Invalid split: {split}")
    if dataset == "old_multi":
        if split_dir is not None:
            raise ValueError("Custom tile lists apply only to new_multi")
        full = MultipleDataset(data_root, band=3)
        if len(full) != 3130:
            raise ValueError(f"Expected 3,130 Old groups, found {len(full)}")
        parts = random_split(full, [2504, 313, 313], generator=torch.Generator().manual_seed(2022))
        test_ids = {full.samples[i][1].stem for i in parts[2].indices}
        expected = (SPLITS / "sen2_mtc_old_test_ids.txt").read_text().split()
        if test_ids != set(expected):
            raise ValueError("Old files do not produce the archived 313 test IDs")
        return parts[MODES.index(split)]
    if dataset == "new_multi":
        subset = Sen2_MTC_New_Multi(data_root, mode=split, split_dir=split_dir)
        if split == "test" and Path(split_dir or NEW_TILES).resolve() == NEW_TILES.resolve():
            expected = (SPLITS / "sen2_mtc_new_test_ids.txt").read_text().split()
            if {target.stem for _, target in subset.samples} != set(expected):
                raise ValueError("New files do not match the archived 687 test IDs")
        return subset
    raise ValueError(f"Unknown dataset: {dataset}")
