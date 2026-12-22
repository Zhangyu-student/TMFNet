# TMFNet

**[TemporalMambaFusionNet: Cloud-Aware Selective Temporal Fusion for Multitemporal Remote Sensing Cloud Removal](https://doi.org/10.1109/LGRS.2026.3687583)**

Yu Zhang, Hairong Tang, Lijia Huang, and Peng Zhang

*IEEE Geoscience and Remote Sensing Letters* (GRSL), vol. 23, Art. 6009105, 2026

[Paper](https://ieeexplore.ieee.org/document/11495197) · [Weights](https://github.com/Zhangyu-student/TMFNet/releases/tag/v1.0.0) · [Quick start](#quick-start) · [Experiments](REPRODUCE.md) · [Citation](#citation)

TMFNet reconstructs a clear RGB image from **three aligned optical observations** of the same scene. It learns to suppress cloud-affected observations at each location. Inference requires only the three input images.

![TMFNet architecture with a shared encoder, cloud-aware temporal fusion and a reconstruction decoder](assets/architecture.png)

A shared encoder extracts spatial features for each date. The cloud-aware head estimates per-date suppression maps. Confidence-weighted temporal fusion combines the skip features, while a selective state-space module processes the sequence of deep features at each pixel. The decoder integrates information from both paths. The temporal module runs in PyTorch without a separate Mamba extension.

## Results and checkpoints

The table gives the values reported in the paper. See the [verification results and reference-image conventions](REPRODUCE.md#release-verification) for measurements on the released checkpoints.

| Dataset | Test groups | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | FID ↓ | Checkpoint |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Sen2_MTC_Old | 313 | 28.3581 | 0.8610 | 0.3099 | 88.8201 | [TMFNet_old.pth](https://github.com/Zhangyu-student/TMFNet/releases/download/v1.0.0/TMFNet_old.pth) |
| Sen2_MTC_New | 687 | 18.8935 | 0.6669 | 0.3048 | 86.5727 | [TMFNet_new.pth](https://github.com/Zhangyu-student/TMFNet/releases/download/v1.0.0/TMFNet_new.pth) |

Both weights are included in [pretrained/](pretrained/). Each file contains 125 float32 parameter tensors with 4,570,086 values. The paper reports 57.56 G MACs for three 256 × 256 RGB inputs.

**Use the matching dataset option.** Old uses the middle temporal state and New averages the temporal states. These settings reproduce the archived predictions and are absent from the weight files. The loader checks the [SHA-256 digests](pretrained/SHA256SUMS) to detect swapped release files and loads the model strictly.

## Quick start

Run from the repository root with a PyTorch build suitable for your hardware. The code was tested on Python 3.10 and 3.12, with PyTorch 2.11.

```bash
git clone https://github.com/Zhangyu-student/TMFNet.git
cd TMFNet
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use the bundled weights and require no benchmark download. To restore a scene, replace the example paths with three spatially aligned patches in temporal order. Use 256 × 256 patches for the benchmark setting.

```bash
python predict.py --dataset old_multi --inputs scene_0.jpg scene_1.jpg scene_2.jpg --output results/old
python predict.py --dataset new_multi --inputs scene_0.tif scene_1.tif scene_2.tif --output results/new --save-attention
```

- `old_multi` reads 8-bit RGB JPEGs. `new_multi` reads the first three channels of HWC TIFFs in RGB order with a digital number scale of 10,000.
- Each command writes `prediction.png` to a fresh output directory. Add `--save-attention` for three grayscale suppression maps. Brighter pixels indicate stronger suppression.
- CUDA is selected when available. Use `--device cpu` for CPU inference or `--checkpoint PATH` to load your own state dictionary.

## Qualitative results

![Three cloudy observations, suppression maps, reconstructions and enlarged regions from Sen2_MTC_New](assets/sen2_mtc_new.png)

[View Sen2_MTC_Old examples](assets/sen2_mtc_old.png) · [Dataset layouts, training and paired evaluation](REPRODUCE.md)

## Citation

```bibtex
@article{zhang2026tmfnet,
  author  = {Zhang, Yu and Tang, Hairong and Huang, Lijia and Zhang, Peng},
  title   = {{TemporalMambaFusionNet}: Cloud-Aware Selective Temporal Fusion for Multitemporal Remote Sensing Cloud Removal},
  journal = {IEEE Geoscience and Remote Sensing Letters},
  year    = {2026},
  volume  = {23},
  pages   = {1--5},
  note    = {Art. no. 6009105},
  doi     = {10.1109/LGRS.2026.3687583}
}
```

## License

The project code is available under the [MIT License](LICENSE).
