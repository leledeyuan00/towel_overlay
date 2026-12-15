"""Optional frozen DINOv2 context for the stride-16 ResNet feature grid."""

import torch
from torch import nn
from torch.nn import functional as F


class DinoContext(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        import timm

        self.backbone = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m", pretrained=False, dynamic_img_size=True
        )
        if weights is not None:
            from safetensors.torch import load_file

            self.backbone.load_state_dict(load_file(str(weights)))
        self.backbone.requires_grad_(False).eval()
        self.projection = nn.Conv2d(384, 256, 1, bias=False)
        # Initially both variants give identical predictions and residual scales.
        nn.init.zeros_(self.projection.weight)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, image, shape):
        h, w = image.shape[-2:]
        if h % 14 or w % 14:
            raise ValueError("DINOv2-S/14 expects multiples of 14")
        with torch.no_grad():
            tokens = self.backbone.forward_features(image)[:, 1:, :]
            grid = tokens.transpose(1, 2).reshape(len(image), 384, h // 14, w // 14)
        features = self.projection(grid)
        return F.interpolate(features, size=shape, mode="bilinear", align_corners=False)
