import pytest
import torch

from src.encoding.interaction_map import InteractionMapEncoder
from src.models.interaction_map_vit import InteractionMapViT
from src.models.baselines import FTTransformerBaseline


class TestInteractionMapEncoder:
    def test_elementwise_product(self):
        encoder = InteractionMapEncoder(n_features=20, grid_size=32, phi="elementwise_product")
        x = torch.randn(16, 20)
        out = encoder(x)
        assert out.shape == (16, 1, 32, 32)

    def test_cosine_similarity(self):
        encoder = InteractionMapEncoder(
            n_features=18, grid_size=32, phi="cosine_similarity", embed_dim=16,
        )
        x = torch.randn(8, 18)
        out = encoder(x)
        assert out.shape == (8, 1, 32, 32)

    def test_bilinear(self):
        encoder = InteractionMapEncoder(
            n_features=20, grid_size=32, phi="bilinear", num_channels=8, embed_dim=16,
        )
        x = torch.randn(16, 20)
        out = encoder(x)
        assert out.shape == (16, 8, 32, 32)

    def test_mlp(self):
        encoder = InteractionMapEncoder(
            n_features=8, grid_size=16, phi="mlp", num_channels=4, embed_dim=16,
        )
        x = torch.randn(4, 8)
        out = encoder(x)
        assert out.shape == (4, 4, 16, 16)

    def test_no_padding_needed(self):
        encoder = InteractionMapEncoder(n_features=32, grid_size=32, phi="elementwise_product")
        x = torch.randn(4, 32)
        out = encoder(x)
        assert out.shape == (4, 1, 32, 32)

    def test_shuffle_map(self):
        encoder = InteractionMapEncoder(
            n_features=20, grid_size=32, phi="bilinear", num_channels=4,
            embed_dim=16, shuffle_map=True,
        )
        x = torch.randn(8, 20)
        out = encoder(x)
        assert out.shape == (8, 4, 32, 32)

    def test_requires_embed_dim(self):
        with pytest.raises(ValueError):
            InteractionMapEncoder(n_features=10, phi="bilinear", embed_dim=0)

    @pytest.mark.parametrize("d", [8, 18, 20, 28])
    def test_various_feature_counts(self, d):
        encoder = InteractionMapEncoder(n_features=d, grid_size=32, phi="elementwise_product")
        x = torch.randn(4, d)
        out = encoder(x)
        assert out.shape == (4, 1, 32, 32)


class TestInteractionMapViT:
    def test_classification(self):
        model = InteractionMapViT(
            n_features=20, n_classes=2, task_type="classification",
            grid_size=32, patch_size=4,
        )
        x = torch.randn(8, 20)
        out = model(x)
        assert out.shape == (8, 2)

    def test_regression(self):
        model = InteractionMapViT(
            n_features=8, n_classes=1, task_type="regression",
            grid_size=32, patch_size=4,
        )
        x = torch.randn(8, 8)
        out = model(x)
        assert out.shape == (8, 1)

    def test_multiclass(self):
        model = InteractionMapViT(
            n_features=18, n_classes=4, task_type="classification",
            grid_size=32, patch_size=4,
        )
        x = torch.randn(4, 18)
        out = model(x)
        assert out.shape == (4, 4)

    @pytest.mark.parametrize("d", [8, 18, 20, 28])
    def test_various_feature_counts(self, d):
        model = InteractionMapViT(
            n_features=d, n_classes=3, task_type="classification",
            grid_size=32, patch_size=4,
        )
        x = torch.randn(4, d)
        out = model(x)
        assert out.shape == (4, 3)

    def test_large_d_dynamic_grid(self):
        """d=50 requires grid_size>32; verify grid_size=52 works."""
        model = InteractionMapViT(
            n_features=50, n_classes=2, task_type="classification",
            grid_size=52, patch_size=4,
            phi="bilinear", num_channels=4, embed_dim=16,
        )
        x = torch.randn(4, 50)
        out = model(x)
        assert out.shape == (4, 2)

    def test_with_bilinear_phi(self):
        model = InteractionMapViT(
            n_features=20, n_classes=2, task_type="classification",
            grid_size=32, patch_size=4,
            phi="bilinear", num_channels=4, embed_dim=16,
        )
        x = torch.randn(4, 20)
        out = model(x)
        assert out.shape == (4, 2)


class TestFTTransformerBaseline:
    def test_classification(self):
        model = FTTransformerBaseline(
            n_features=20, n_classes=2, task_type="classification",
        )
        x = torch.randn(8, 20)
        out = model(x)
        assert out.shape == (8, 2)

    def test_regression(self):
        model = FTTransformerBaseline(
            n_features=8, n_classes=1, task_type="regression",
        )
        x = torch.randn(8, 8)
        out = model(x)
        assert out.shape == (8, 1)
