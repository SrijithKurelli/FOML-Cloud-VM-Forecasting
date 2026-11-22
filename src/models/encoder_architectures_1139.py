"""TCN and TSMixer architectures for the Bitbrains 1139-VM experiment."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Module):
    """A Conv1d with left-only padding (no access to future time steps)."""

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int, dilation: int = 1):
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.left_padding:
            x = F.pad(x, (self.left_padding, 0))
        return self.conv(x)


class TemporalResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.conv1 = CausalConv1d(
            in_channels, out_channels, kernel_size, dilation
        )
        self.norm1 = nn.BatchNorm1d(out_channels)
        self.conv2 = CausalConv1d(
            out_channels, out_channels, kernel_size, dilation
        )
        self.norm2 = nn.BatchNorm1d(out_channels)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.residual = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual(x)
        out = self.dropout(self.activation(self.norm1(self.conv1(x))))
        out = self.dropout(self.activation(self.norm2(self.conv2(out))))
        return self.activation(out + residual)


class TCNForecaster(nn.Module):
    """Temporal convolutional encoder with a direct multi-horizon head."""

    def __init__(self, n_features: int = 9, lookback: int = 12,
                 forecast_steps: int = 12, channels: int = 64,
                 kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        self.n_features = n_features
        self.lookback = lookback
        self.forecast_steps = forecast_steps
        self.channels = channels
        self.kernel_size = kernel_size
        self.dropout_rate = dropout

        self.encoder = nn.Sequential(
            TemporalResidualBlock(n_features, channels, kernel_size, 1, dropout),
            TemporalResidualBlock(channels, channels, kernel_size, 2, dropout),
            TemporalResidualBlock(channels, channels, kernel_size, 4, dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(channels, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, forecast_steps * 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input [batch, time, features]; TCN operates on [batch, features, time].
        encoded = self.encoder(x.transpose(1, 2))
        context = encoded[:, :, -1]
        return self.head(context).reshape(-1, self.forecast_steps, 2)


class MixerBlock(nn.Module):
    """Residual time-mixing and feature-mixing MLP block."""

    def __init__(self, lookback: int, n_features: int,
                 time_hidden: int, feature_hidden: int, dropout: float):
        super().__init__()
        self.time_norm = nn.LayerNorm(n_features)
        self.time_mlp = nn.Sequential(
            nn.Linear(lookback, time_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(time_hidden, lookback),
            nn.Dropout(dropout),
        )
        self.feature_norm = nn.LayerNorm(n_features)
        self.feature_mlp = nn.Sequential(
            nn.Linear(n_features, feature_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_hidden, n_features),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Mix time independently for each feature.
        residual = self.time_norm(x).transpose(1, 2)
        x = x + self.time_mlp(residual).transpose(1, 2)
        # Then mix features independently at each time step.
        x = x + self.feature_mlp(self.feature_norm(x))
        return x


class TSMixerForecaster(nn.Module):
    """TSMixer-style encoder with temporal and cross-feature MLP mixing."""

    def __init__(self, n_features: int = 9, lookback: int = 12,
                 forecast_steps: int = 12, n_blocks: int = 4,
                 time_hidden: int = 32, feature_hidden: int = 64,
                 head_hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.n_features = n_features
        self.lookback = lookback
        self.forecast_steps = forecast_steps
        self.n_blocks = n_blocks
        self.time_hidden = time_hidden
        self.feature_hidden = feature_hidden
        self.head_hidden = head_hidden
        self.dropout_rate = dropout

        self.blocks = nn.Sequential(*[
            MixerBlock(
                lookback, n_features, time_hidden,
                feature_hidden, dropout
            )
            for _ in range(n_blocks)
        ])
        self.final_norm = nn.LayerNorm(n_features)
        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(lookback * n_features, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, forecast_steps * 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.final_norm(self.blocks(x))
        return self.head(encoded).reshape(-1, self.forecast_steps, 2)


def build_forecaster(model_name: str, n_features: int = 9,
                     lookback: int = 12, forecast_steps: int = 12,
                     config: dict | None = None) -> nn.Module:
    """Create a model, optionally using its saved architecture config."""
    config = config or {}
    common = {
        "n_features": n_features,
        "lookback": lookback,
        "forecast_steps": forecast_steps,
    }
    if model_name == "tcn":
        return TCNForecaster(
            **common,
            channels=int(config.get("channels", 64)),
            kernel_size=int(config.get("kernel_size", 3)),
            dropout=float(config.get("dropout", 0.1)),
        )
    if model_name == "tsmixer":
        return TSMixerForecaster(
            **common,
            n_blocks=int(config.get("n_blocks", 4)),
            time_hidden=int(config.get("time_hidden", 32)),
            feature_hidden=int(config.get("feature_hidden", 64)),
            head_hidden=int(config.get("head_hidden", 128)),
            dropout=float(config.get("dropout", 0.1)),
        )
    raise ValueError(f"Unsupported model: {model_name!r}")
