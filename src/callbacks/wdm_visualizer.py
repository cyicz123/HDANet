import random
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import TensorBoardLogger
from PIL import Image
from torchvision import transforms
from torchvision.utils import make_grid


class WDMVisualizer(Callback):
    """Callback to visualize WDM heatmaps, input frames, and optional map overlays on TensorBoard."""

    def __init__(
        self,
        background_image_path: Optional[str] = None,
        alpha: float = 0.5,
        images_num: int = 2,
    ) -> None:
        super().__init__()
        self.images_num = images_num
        self.alpha = alpha
        self.background_image: Optional[torch.Tensor] = None

        if background_image_path:
            transform = transforms.Compose(
                [
                    transforms.Resize((140, 80)),
                    transforms.ToTensor(),
                ]
            )
            try:
                img = Image.open(background_image_path).convert("RGB")
                self.background_image = transform(img)
            except FileNotFoundError:
                print(
                    f"Warning: Background image not found at {background_image_path}, "
                    "skipping WDM Overlay only."
                )

    def on_validation_batch_start(
        self, trainer, pl_module, batch, batch_idx, dataloader_idx=0
    ) -> None:
        if batch_idx != 0:
            return
        logger = trainer.logger
        if not isinstance(logger, TensorBoardLogger):
            return

        batch_size = batch[0][0].shape[0]
        rand_idx = random.randint(0, batch_size - 1)
        wdm = batch[0][0][rand_idx].detach().cpu()
        images = batch[0][1][rand_idx].detach().cpu()

        # Min-max normalize a visualization copy only (never mutate model inputs)
        wdm_np = wdm.squeeze().numpy().astype(np.float32, copy=True)
        wdm_min = float(np.min(wdm_np))
        wdm_max = float(np.max(wdm_np))
        if wdm_max > wdm_min:
            wdm_vis = (wdm_np - wdm_min) / (wdm_max - wdm_min)
        else:
            wdm_vis = np.zeros_like(wdm_np)

        cmap = plt.get_cmap("jet")
        wdm_heatmap_rgba = cmap(wdm_vis)
        wdm_heatmap_rgb = np.delete(wdm_heatmap_rgba, 3, 2).astype(np.float32)
        wdm_heatmap_tensor = torch.from_numpy(wdm_heatmap_rgb).permute(2, 0, 1)

        logger.experiment.add_image(
            "WDM Heatmap",
            wdm_heatmap_tensor,
            global_step=trainer.global_step,
        )

        if images.numel() > 0 and images.shape[0] >= 3 and images.shape[0] % 3 == 0:
            split_images = torch.split(images, 3, dim=0)
            img_grid = make_grid(list(split_images), nrow=self.images_num)
            logger.experiment.add_image(
                "Input Images",
                img_grid,
                global_step=trainer.global_step,
            )

        if self.background_image is not None:
            resized_heatmap = F.interpolate(
                wdm_heatmap_tensor.unsqueeze(0),
                size=(140, 80),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            overlay = self.alpha * self.background_image + (1 - self.alpha) * resized_heatmap
            logger.experiment.add_image(
                "WDM Overlay",
                overlay,
                global_step=trainer.global_step,
            )