import torch
import torch.nn as nn
import torch.nn.functional as F


class InteractionMapEncoder(nn.Module):
    """Encodes tabular features into a d x d interaction map for ViT input.

    interaction_matrix[i, j] = phi(x_i, x_j)

    Supports multiple interaction functions (phi):
    - elementwise_product: x_i * x_j (C=1, no learnable params)
    - cosine_similarity: cos_sim(embed_i, embed_j) (C=1, requires embed_dim>0)
    - bilinear: embed_i^T W_k embed_j for k=1..C (requires embed_dim>0)
    - mlp: MLP(concat(embed_i, embed_j)) (requires embed_dim>0)

    Output: (batch, C, grid_size, grid_size) — zero-padded from d x d.
    """

    def __init__(
        self,
        n_features: int,
        grid_size: int = 32,
        phi: str = "elementwise_product",
        num_channels: int = 1,
        embed_dim: int = 0,
        shuffle_map: bool = False,
    ):
        super().__init__()
        self.n_features = n_features
        self.grid_size = grid_size
        self.phi = phi
        self.num_channels = num_channels
        self.embed_dim = embed_dim
        self.shuffle_map = shuffle_map

        if shuffle_map:
            self.register_buffer("perm", torch.randperm(n_features))

        if phi in ("cosine_similarity", "bilinear", "mlp") and embed_dim <= 0:
            raise ValueError(f"phi='{phi}' requires embed_dim > 0")

        # Feature embedding: scalar -> vector per feature
        if embed_dim > 0:
            self.feature_embedder = nn.Sequential(
                nn.Linear(1, embed_dim),
                nn.ReLU(),
            )

        # Phi-specific parameters
        if phi == "bilinear":
            self.bilinear_weights = nn.Parameter(
                torch.randn(num_channels, embed_dim, embed_dim) * (1.0 / embed_dim)
            )
        elif phi == "mlp":
            self.interaction_mlp = nn.Sequential(
                nn.Linear(2 * embed_dim, 4 * embed_dim),
                nn.ReLU(),
                nn.Linear(4 * embed_dim, num_channels),
            )

        # Normalize interaction maps to stabilize ViT input
        out_channels = num_channels if phi != "elementwise_product" else 1
        self.norm = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, d) preprocessed tabular features
        Returns:
            (batch, C, grid_size, grid_size) interaction map
        """
        batch_size = x.shape[0]
        d = self.n_features

        if self.phi == "elementwise_product":
            # Outer product: (batch, d, d), no embedding needed
            # x_i * x_j for all pairs
            interaction = x.unsqueeze(2) * x.unsqueeze(1)  # (batch, d, d)
            interaction = interaction.unsqueeze(1)  # (batch, 1, d, d)
        else:
            # Embed features: (batch, d) -> (batch, d, embed_dim)
            x_embed = self.feature_embedder(x.unsqueeze(-1))  # (batch, d, embed_dim)

            if self.phi == "cosine_similarity":
                # Pairwise cosine similarity: (batch, d, d)
                x_norm = F.normalize(x_embed, p=2, dim=-1)  # (batch, d, embed_dim)
                interaction = torch.bmm(x_norm, x_norm.transpose(1, 2))  # (batch, d, d)
                interaction = interaction.unsqueeze(1)  # (batch, 1, d, d)

            elif self.phi == "bilinear":
                # embed_i^T W_k embed_j for each channel k
                # x_embed: (batch, d, E), weights: (C, E, E)
                # For each channel: (batch, d, E) @ (E, E) -> (batch, d, E)
                # then (batch, d, E) @ (batch, E, d) -> (batch, d, d)
                channels = []
                for k in range(self.num_channels):
                    Wx = torch.matmul(x_embed, self.bilinear_weights[k])  # (batch, d, E)
                    ch = torch.bmm(Wx, x_embed.transpose(1, 2))  # (batch, d, d)
                    channels.append(ch)
                interaction = torch.stack(channels, dim=1)  # (batch, C, d, d)

            elif self.phi == "mlp":
                # MLP(concat(embed_i, embed_j)) for all i, j pairs
                # Expand for pairwise: (batch, d, 1, E) and (batch, 1, d, E)
                x_i = x_embed.unsqueeze(2).expand(-1, -1, d, -1)  # (batch, d, d, E)
                x_j = x_embed.unsqueeze(1).expand(-1, d, -1, -1)  # (batch, d, d, E)
                pairs = torch.cat([x_i, x_j], dim=-1)  # (batch, d, d, 2E)
                interaction = self.interaction_mlp(pairs)  # (batch, d, d, C)
                interaction = interaction.permute(0, 3, 1, 2)  # (batch, C, d, d)

        # Shuffle rows and columns with a fixed permutation (ablation)
        if self.shuffle_map:
            perm = self.perm
            interaction = interaction[:, :, perm][:, :, :, perm]

        # Normalize before padding so stats aren't diluted by zeros
        interaction = self.norm(interaction)

        # Zero-pad to grid_size x grid_size
        pad_h = self.grid_size - d
        pad_w = self.grid_size - d
        if pad_h > 0 or pad_w > 0:
            # F.pad expects (left, right, top, bottom) for 4D input
            interaction = F.pad(interaction, (0, pad_w, 0, pad_h), mode="constant", value=0)

        return interaction
