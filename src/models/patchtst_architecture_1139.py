"""PatchTST-style multivariate forecaster for the Bitbrains 1139-VM study.

The temporal encoder follows PatchTST's two central ideas:
  1. Convert each feature channel into overlapping temporal patches.
  2. Apply one shared Transformer encoder independently to each channel.

A joint readout then fuses the encoded channels to forecast CPU and memory.
This joint readout is an adaptation for the project's two-target multivariate
forecasting task; it is not a verbatim reproduction of the paper's head.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class PatchTSTForecaster(nn.Module):
    def __init__(
        self,
        n_features: int = 9,
        lookback: int = 12,
        forecast_steps: int = 12,
        patch_length: int = 4,
        patch_stride: int = 2,
        d_model: int = 64,
        n_heads: int = 4,
        e_layers: int = 2,
        d_ff: int = 128,
        dropout: float = 0.1,
        head_hidden: int = 128,
    ) -> None:
        super().__init__()
        if patch_length <= 0 or patch_stride <= 0:
            raise ValueError("patch_length and patch_stride must be positive")
        if lookback < patch_length:
            raise ValueError("lookback must be >= patch_length")
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.n_features = n_features
        self.lookback = lookback
        self.forecast_steps = forecast_steps
        self.patch_length = patch_length
        self.patch_stride = patch_stride
        self.d_model = d_model
        self.n_heads = n_heads
        self.e_layers = e_layers
        self.d_ff = d_ff
        self.dropout_rate = dropout
        self.head_hidden = head_hidden
        self.n_patches = 1 + (lookback - patch_length) // patch_stride

        # Shared patch projection and Transformer weights across all channels.
        self.patch_embedding = nn.Linear(patch_length, d_model)
        self.position_embedding = nn.Parameter(
            torch.zeros(1, self.n_patches, d_model)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=e_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        self.dropout = nn.Dropout(dropout)

        # Joint readout allows cross-feature interaction after channel-wise
        # temporal encoding, and emits both target series in one direct head.
        readout_width = n_features * self.n_patches * d_model
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(readout_width, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, forecast_steps * 2),
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        nn.init.xavier_uniform_(self.patch_embedding.weight)
        nn.init.zeros_(self.patch_embedding.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                f"Expected [batch, time, features], got shape {tuple(x.shape)}"
            )
        batch, length, features = x.shape
        if length != self.lookback or features != self.n_features:
            raise ValueError(
                f"Expected [batch, {self.lookback}, {self.n_features}], "
                f"got {tuple(x.shape)}"
            )

        # [B,L,C] -> [B,C,L] -> [B*C,n_patches,patch_length].
        channel_series = x.transpose(1, 2).contiguous()
        patches = channel_series.unfold(
            dimension=-1,
            size=self.patch_length,
            step=self.patch_stride,
        )
        patches = patches.reshape(
            batch * features, self.n_patches, self.patch_length
        )

        tokens = self.patch_embedding(patches)
        tokens = self.dropout(tokens + self.position_embedding)
        encoded = self.encoder(tokens)

        # Restore channels, fuse them in a multi-target forecasting head.
        encoded = encoded.reshape(
            batch, features, self.n_patches, self.d_model
        )
        output = self.head(encoded)
        return output.reshape(batch, self.forecast_steps, 2)


def build_patchtst(
    n_features: int = 9,
    lookback: int = 12,
    forecast_steps: int = 12,
    config: dict | None = None,
) -> PatchTSTForecaster:
    config = config or {}
    return PatchTSTForecaster(
        n_features=n_features,
        lookback=lookback,
        forecast_steps=forecast_steps,
        patch_length=int(config.get("patch_length", 4)),
        patch_stride=int(config.get("patch_stride", 2)),
        d_model=int(config.get("d_model", 64)),
        n_heads=int(config.get("n_heads", 4)),
        e_layers=int(config.get("e_layers", 2)),
        d_ff=int(config.get("d_ff", 128)),
        dropout=float(config.get("dropout", 0.1)),
        head_hidden=int(config.get("head_hidden", 128)),
    )
