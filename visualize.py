"""Save RGB reconstructions and any available cloud suppression maps."""
from pathlib import Path

import numpy as np
import torch.nn.functional as F
from matplotlib.figure import Figure


def _stretch(image):
    """Apply a per-channel percentile stretch only for the visual preview."""
    rgb = image.detach().cpu().permute(1, 2, 0).numpy()
    low, high = np.percentile(rgb, [2, 98], axis=(0, 1))
    return np.clip((rgb - low) / np.maximum(high - low, 1e-8), 0, 1)


def visualize_comparison(cloudy_input, output, target, epoch, save_dir,
                         att_layer1=None, att_layer2=None):
    """Draw three inputs, the prediction, the reference and available maps."""
    layers = [maps for maps in (att_layer1, att_layer2) if maps is not None]
    rows = 1 + len(layers)
    fig = Figure(figsize=(15, 3.3 * rows), layout="constrained")
    images = [*cloudy_input, output, target]
    titles = ["Input 1", "Input 2", "Input 3", "Prediction", "Reference"]
    for col, (image, title) in enumerate(zip(images, titles), start=1):
        ax = fig.add_subplot(rows, 5, col)
        ax.imshow(_stretch(image))
        ax.set_title(title)
        ax.set_axis_off()

    for row, maps in enumerate(layers, start=1):
        start = row * 5 + (5 - len(maps)) // 2 + 1
        for index, attention in enumerate(maps):
            attention = attention.detach().cpu()
            if attention.ndim == 3:
                attention = attention[0]
            resized = F.interpolate(
                attention[None, None], size=cloudy_input.shape[-2:],
                mode="bilinear", align_corners=False,
            )
            ax = fig.add_subplot(rows, 5, start + index)
            ax.imshow(resized[0, 0].numpy(), cmap="viridis", vmin=0, vmax=1)
            ax.set_title(f"Cloud suppression {index + 1}")
            ax.set_axis_off()

    path = Path(save_dir) / f"epoch_{epoch}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    return path
