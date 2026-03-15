import torch
import torch.nn as nn
from timm.models.vision_transformer import VisionTransformer

from src.encoding.interaction_map import InteractionMapEncoder


class InteractionMapViT(nn.Module):
    """End-to-end model: tabular features -> interaction map -> ViT -> prediction."""

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        task_type: str = "classification",
        grid_size: int = 32,
        patch_size: int = 4,
        phi: str = "elementwise_product",
        num_channels: int = 1,
        embed_dim: int = 0,
        shuffle_map: bool = False,
        vit_embed_dim: int = 192,
        vit_depth: int = 6,
        vit_num_heads: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.task_type = task_type

        self.encoder = InteractionMapEncoder(
            n_features=n_features,
            grid_size=grid_size,
            phi=phi,
            num_channels=num_channels,
            embed_dim=embed_dim,
            shuffle_map=shuffle_map,
        )

        # Determine actual number of input channels from encoder
        in_chans = 1 if phi == "elementwise_product" or phi == "cosine_similarity" else num_channels

        # Output dimension: n_classes for classification, 1 for regression
        out_dim = n_classes if task_type == "classification" else 1

        self.vit = VisionTransformer(
            img_size=grid_size,
            patch_size=patch_size,
            in_chans=in_chans,
            num_classes=out_dim,
            embed_dim=vit_embed_dim,
            depth=vit_depth,
            num_heads=vit_num_heads,
            drop_rate=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, d) preprocessed tabular features
        Returns:
            (batch, n_classes) logits for classification or (batch, 1) for regression
        """
        img = self.encoder(x)  # (batch, C, grid_size, grid_size)
        logits = self.vit(img)  # (batch, out_dim)
        return logits
