# Reproducing TMFNet experiments

Install [the dependencies](README.md#quick-start) and run the commands from the repository root. The two RGB state dictionaries are included. Supply your own copies of the two datasets.

## Data and splits

Each group contains three co-registered observations and one clear target. Replace the example paths below with the corresponding local roots.

```text
data/old/multipleImage/
  cloudy/<id>_0.jpg, <id>_1.jpg, <id>_2.jpg
  clear/<id>.jpg

data/new/Sen2_MTC/<tile>/
  cloud/<tile>_<index>_0.tif, <tile>_<index>_1.tif, <tile>_<index>_2.tif
  cloudless/<tile>_<index>.tif
```

| Dataset | Training | Validation | Test | Split implementation |
| --- | ---: | ---: | ---: | --- |
| Sen2_MTC_Old | 2,504 | 313 | 313 | Sort target filenames and apply PyTorch `random_split` with seed 2022. |
| Sen2_MTC_New | 2,380 | 350 | 687 | Use [34, 5 and 10 disjoint tile lists](splits/sen2_mtc_new). |

The [Old](splits/sen2_mtc_old_test_ids.txt) and [New](splits/sen2_mtc_new_test_ids.txt) test IDs were checked against all 1,000 archived TMFNet predictions. Some copies of New contain a different 700-group test split. The bundled lists reproduce the 687-group evaluation. To supply an alternative New split, pass the same `--split-dir` to training and evaluation. It must contain `train.txt`, `val.txt` and `test.txt` with one unique tile per line.

## Training

```bash
python main_tmp.py --dataset old_multi --data-root data/old/multipleImage --save-dir checkpoints/old
python main_tmp.py --dataset new_multi --data-root data/new --save-dir checkpoints/new
```

The default schedule uses AdamW, a learning rate of 0.0001, cosine annealing, 150 epochs and a batch size of 8. The objective is L1 + (1 − SSIM). New applies the same rotation and flip to all observations and their target during training.

The training entry point loads only training and validation samples. Validation runs every 10 epochs for Old and every epoch for New, including the final epoch in both cases. Each validation step writes `model_epoch_<epoch>.pth`, and a lower validation MSE updates `best.pth`. Validation previews, `train_logs.csv` and TensorBoard events are saved under `--save-dir`. Use a separate directory for each run.

Override `--epochs`, `--batch-size`, `--num-workers`, `--valid-interval` or `--device` as needed. The `--pretrained` option starts a new optimizer and scheduler from a compatible model state dictionary. To assess a trained model on the held-out split, supply its path with `--checkpoint` in the evaluation commands.

## Paired evaluation

```bash
python test_png_old.py --data-root data/old/multipleImage --output results/old_eval --perceptual
python test_png.py --data-root data/new --output results/new_eval --perceptual
```

Both commands use [predict.py](predict.py) and the matching bundled model. The output contains predictions in `fid_generated/`, references in `fid_real/`, `protocol.txt` and the per-image CSV and summary under `metrics/`. Use an empty output directory for each run. The default batch size is 1.

Without `--perceptual` the evaluator computes PSNR, SSIM and RGB spectral angle (degrees). The additional LPIPS and Clean-FID feature extractors may require a first-use download. LPIPS uses AlexNet and inputs mapped to [−1, 1]. Clean-FID uses clean mode on the paired RGB PNG folders.

To evaluate two existing folders, provide matching filenames and only 8-bit RGB PNG files.

```bash
python eval.py --gt-dir results/new_eval/fid_real --pred-dir results/new_eval/fid_generated --output results/new_metrics --perceptual
```

## Release verification

The reference scripts pass three images to `TemporalMambaFusionNet` with `base=48`, two selective state-space blocks and the cloud-aware head enabled. The model accepts `[B, 3, 3, H, W]` and returns an RGB reconstruction, three suppression maps and a reserved third output. Spatial dimensions must be divisible by four.

**Temporal fusion.** The paper describes temporal averaging. Replaying both available settings on every test group identified the middle state (`use_target_token=True`) as the matching setting for the archived Old outputs. New uses the temporal mean (`False`). The choice is made in [setup_utils.py](setup_utils.py). With those settings, the largest absolute deviation from either archive was one 8-bit level per channel. Strict loading alone cannot distinguish the two readouts.

**Image conversion.** The loader divides JPEG values by 255 and New TIFF values by 10,000, then applies the network normalization `(x − 0.5) / 0.5`. Old predictions are mapped back to [0, 255] and truncated. For New, each prediction and reference is converted back to digital numbers, clipped to [0, 2000] and jointly stretched across its three channels before 8-bit export.

**Old reference images.** The default preserves decoded JPEG bytes. Earlier evaluation exports truncated the normalized reference during conversion back to uint8. The two conversions can differ by one level. The paper's Old PSNR and SSIM correspond to decoded JPEGs. Its LPIPS and FID match the values recorded with the earlier reference export. To reproduce that export, run the command below. Each invocation uses one set of references for all metrics.

```bash
python test_png_old.py --data-root data/old/multipleImage --output results/old_legacy --legacy-old-reference --perceptual
```

| Verification run | Groups | PSNR (dB) | SSIM | LPIPS | FID |
| --- | ---: | ---: | ---: | ---: | ---: |
| Old, decoded JPEG | 313 | 28.3581 | 0.8610 | 0.3058 | 88.5609 |
| Old, legacy reference export | 313 | 28.1481 | 0.8575 | 0.3099 | 88.8211 |
| New, RGB stretch | 687 | 18.8935 | 0.6669 | 0.3048 | 86.5733 |

These are measurements from the bundled checkpoints. The [README table](README.md#results-and-checkpoints) retains the published values. Verification used Python 3.12, PyTorch 2.11 with CUDA 12.8, scikit-image 0.26, LPIPS 0.1.4 and clean-fid 0.1.35, with TF32 disabled. Small numerical differences can change the last digits of FID.

## Weight integrity

From the repository root, verify the files with a SHA-256 utility. On Linux the following command checks both.

```bash
(cd pretrained && sha256sum -c SHA256SUMS)
```

The two files each contain 125 model parameter tensors. They omit optimizer state and training images. The two original skip-gate modules are retained for state-dictionary compatibility. The skip path directly weights features by normalized confidence. The three files named `models/mamba_no_*.py` are research ablations and have no bundled pretrained checkpoints.
