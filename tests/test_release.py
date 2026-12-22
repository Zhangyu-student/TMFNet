"""Offline checks for the released models, split selection and reference conversion."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import tifffile
import torch

from dataset import load_split, NEW_TILES, _new_tiles
from eval import evaluate
from metrics import reference_rgb
from models.TMFNet import TemporalMambaFusionNet
from models.mamba_test import TemporalMambaFusionNet as LegacyImport
from predict import default_checkpoint, predict_one
from setup_utils import create_dataloaders, load_model, RELEASED_DATASETS
from training_utils import save_model


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(min(4, cls.threads))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_checkpoints_and_readouts(self):
        self.assertIs(LegacyImport, TemporalMambaFusionNet)
        for dataset in ("old_multi", "new_multi"):
            checkpoint = default_checkpoint(dataset)
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            self.assertEqual(RELEASED_DATASETS[digest], dataset)
            model = load_model(checkpoint, "cpu", dataset).eval()
            self.assertEqual(model.fuse_deep.use_target_token, dataset == "old_multi")
            self.assertEqual(sum(p.numel() for p in model.parameters()), 4_570_086)
            with torch.inference_mode():
                out, maps, _ = model(torch.zeros(1, 3, 3, 32, 32))
            self.assertEqual(out.shape, (1, 3, 32, 32))
            self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(len(maps), 3)
            self.assertTrue(all(tuple(m.shape) == (1, 1, 8, 8) for m in maps))

    def test_swapped_and_incomplete_weights_fail(self):
        with self.assertRaisesRegex(ValueError, "old_multi"):
            load_model(default_checkpoint("old_multi"), "cpu", "new_multi")
        bad = self.root / "incomplete.pth"
        torch.save({}, bad)
        with self.assertRaises(RuntimeError):
            load_model(bad, "cpu", "new_multi")

    def test_new_split_and_training_loaders(self):
        tiles = _new_tiles(NEW_TILES)
        self.assertEqual([len(tiles[k]) for k in ("train", "val", "test")], [34, 5, 10])
        # Only train and val have files. Reading a test image would fail.
        for split, tile in (("train", "A"), ("val", "B"), ("test", "C")):
            (self.root / f"{split}.txt").write_text(tile)
            if split == "test":
                continue
            folder = self.root / "Sen2_MTC" / tile
            (folder / "cloudless").mkdir(parents=True)
            (folder / "cloud").mkdir()
            data = np.full((32, 32, 4), 1000, dtype=np.uint16)
            data[:, :, 3] = 8000
            tifffile.imwrite(folder / "cloudless" / f"{tile}_1.tif", data)
            for t in range(3):
                tifffile.imwrite(folder / "cloud" / f"{tile}_1_{t}.tif", data)
        args = SimpleNamespace(dataset="new_multi", data_root=self.root, split_dir=self.root,
                               device="cpu", num_workers=0, batch_size=1)
        train, valid = create_dataloaders(args)
        self.assertTrue(train.dataset.augment)
        self.assertFalse(valid.dataset.augment)
        batch = next(iter(valid))
        self.assertEqual(batch["path"], ["B_1.png"])
        self.assertEqual(tuple(batch["cond_image"].shape), (1, 3, 3, 32, 32))
        self.assertTrue(torch.allclose(batch["cond_image"], torch.tensor(-0.8)))
        (self.root / "test.txt").write_text("B")
        with self.assertRaisesRegex(ValueError, "overlapping"):
            load_split("new_multi", self.root, "val", self.root)

    def test_old_split_is_seeded_and_disjoint(self):
        # Provide only target names, using the real archived IDs at the seeded test positions.
        ids = (NEW_TILES.parent / "sen2_mtc_old_test_ids.txt").read_text().split()
        positions = torch.randperm(3130, generator=torch.Generator().manual_seed(2022))[-313:]
        names = [f"unused_{i}" for i in range(3130)]
        for pos, name in zip(positions, ids):
            names[int(pos)] = name
        dataset = [(None, Path(f"{name}.jpg")) for name in names]
        with patch("dataset.MultipleDataset") as factory:
            factory.return_value.samples = dataset
            factory.return_value.__len__.return_value = 3130
            parts = [set(load_split("old_multi", self.root, mode).indices)
                     for mode in ("train", "val", "test")]
        self.assertEqual(list(map(len, parts)), [2504, 313, 313])
        self.assertEqual(len(set.union(*parts)), 3130)

    def test_old_reference_round_trip(self):
        source = torch.arange(256, dtype=torch.float32).reshape(1, 16, 16).expand(3, -1, -1)
        x = (source / 255.0 - 0.5) / 0.5
        normal = reference_rgb(x, "old_multi")
        self.assertTrue(np.array_equal(normal[:, :, 0].flatten(), np.arange(256)))
        self.assertFalse(np.array_equal(normal, reference_rgb(x, "old_multi", legacy=True)))

    def test_standalone_triplet_and_output_safety(self):
        paths = [self.root / f"{i}.jpg" for i in range(3)]
        for path in paths:
            Image.new("RGB", (32, 32), color=(45, 68, 102)).save(path)
        dest = predict_one("old_multi", paths, self.root / "out",
                           default_checkpoint("old_multi"), "cpu", True)
        self.assertTrue(dest.is_file())
        self.assertEqual(len(list((dest.parent / "attention").glob("*.png"))), 3)
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            evaluate(dest.parent / "attention", self._single_png(), self.root / "scores",
                     perceptual=False)

    def _single_png(self):
        folder = self.root / "other"
        folder.mkdir()
        Image.new("RGB", (32, 32)).save(folder / "other.png")
        return folder

    def test_best_requires_improved_validation_mse(self):
        model = torch.nn.Linear(2, 1)
        best = save_model(model, 1, self.root, 0.1, float("inf"))
        first = (self.root / "best.pth").read_bytes()
        with torch.no_grad():
            model.weight.add_(1.0)
        self.assertEqual(save_model(model, 2, self.root, 0.3, best), 0.1)
        self.assertEqual((self.root / "best.pth").read_bytes(), first)
