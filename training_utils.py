"""Optimization, checkpointing and validation previews for TMFNet."""
import numpy as np
import torch
from PIL import Image
from torch.optim.lr_scheduler import CosineAnnealingLR

from visualize import visualize_comparison


def create_optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)


def create_scheduler(optimizer, epochs):
    return CosineAnnealingLR(optimizer, T_max=epochs)


def save_model(model, epoch, save_dir, val_mse, best_mse):
    """Keep each validation checkpoint and the lowest validation MSE so far."""
    torch.save(model.state_dict(), save_dir / f"model_epoch_{epoch}.pth")
    if val_mse < best_mse:
        torch.save(model.state_dict(), save_dir / "best.pth")
        return val_mse
    return best_mse


def save_preview(inputs, outputs, targets, suppression, epoch, save_dir, writer):
    """Reuse the first validation observation group and its suppression maps."""
    folder = save_dir / "visualizations"
    folder.mkdir(parents=True, exist_ok=True)
    visualize_comparison(
        cloudy_input=inputs[0].cpu(),
        output=outputs[0].cpu(),
        target=targets[0].cpu(),
        epoch=epoch,
        save_dir=folder,
        att_layer1=[attention[0].cpu() for attention in suppression],
        att_layer2=None,
    )
    with Image.open(folder / f"epoch_{epoch}.png") as image:
        image.thumbnail((1200, 800))
        writer.add_image("Validation/preview", np.array(image.convert("RGB")), epoch,
                         dataformats="HWC")
