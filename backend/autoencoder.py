"""Configurable PyTorch Deep Autoencoder for Unsupervised Credit Card Fraud Detection."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


def get_activation(name: str) -> nn.Module:
    """Return an activation module by name."""
    key = name.lower()
    if key == "relu":
        return nn.ReLU()
    if key == "leaky_relu":
        return nn.LeakyReLU(0.1)
    if key == "elu":
        return nn.ELU()
    if key == "gelu":
        return nn.GELU()
    if key == "silu":
        return nn.SiLU()
    if key == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {name}")


def get_norm(norm_type: str | None, dim: int) -> nn.Module | None:
    """Return a normalization layer if enabled."""
    if norm_type is None or norm_type == "none":
        return None
    if norm_type == "batch":
        return nn.BatchNorm1d(dim)
    if norm_type == "layer":
        return nn.LayerNorm(dim)
    raise ValueError(f"Unsupported norm type: {norm_type}")


class FraudAutoencoder(nn.Module):
    """Symmetric Deep Autoencoder with configurable architecture, regularization, and latent bottleneck."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (24, 16),
        latent_dim: int = 8,
        activation: str = "silu",
        dropout: float = 0.0,
        norm_type: str | None = "layer",
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dims = list(hidden_dims)
        self.latent_dim = int(latent_dim)
        self.activation_name = activation
        self.dropout_rate = float(dropout)
        self.norm_type = norm_type

        # Build Encoder
        enc_layers: list[nn.Module] = []
        in_features = self.input_dim
        for h_dim in self.hidden_dims:
            enc_layers.append(nn.Linear(in_features, h_dim))
            norm_layer = get_norm(norm_type, h_dim)
            if norm_layer is not None:
                enc_layers.append(norm_layer)
            enc_layers.append(get_activation(activation))
            if self.dropout_rate > 0.0:
                enc_layers.append(nn.Dropout(self.dropout_rate))
            in_features = h_dim
        enc_layers.append(nn.Linear(in_features, self.latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        # Build Decoder (mirror of encoder)
        dec_layers: list[nn.Module] = []
        in_features = self.latent_dim
        for h_dim in reversed(self.hidden_dims):
            dec_layers.append(nn.Linear(in_features, h_dim))
            norm_layer = get_norm(norm_type, h_dim)
            if norm_layer is not None:
                dec_layers.append(norm_layer)
            dec_layers.append(get_activation(activation))
            if self.dropout_rate > 0.0:
                dec_layers.append(nn.Dropout(self.dropout_rate))
            in_features = h_dim
        dec_layers.append(nn.Linear(in_features, self.input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Project input transactions into compressed latent space."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct transactions from latent space representation."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode and reconstruct input, returning (reconstruction, latent_z)."""
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z

    def architecture_summary(self) -> dict:
        """Return structured metadata describing encoder, bottleneck, and decoder layers."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        encoder_dims = [self.input_dim, *self.hidden_dims, self.latent_dim]
        decoder_dims = [self.latent_dim, *reversed(self.hidden_dims), self.input_dim]

        return {
            "input_dim": self.input_dim,
            "encoder_hidden_dims": self.hidden_dims,
            "latent_dim": self.latent_dim,
            "decoder_hidden_dims": list(reversed(self.hidden_dims)),
            "encoder_flow": encoder_dims,
            "decoder_flow": decoder_dims,
            "activation": self.activation_name,
            "dropout": self.dropout_rate,
            "norm_type": self.norm_type or "none",
            "compression_ratio": round(self.input_dim / max(self.latent_dim, 1), 2),
            "total_parameters": int(total_params),
            "trainable_parameters": int(trainable_params),
        }


def compute_reconstruction_errors(
    x_true: torch.Tensor,
    x_recon: torch.Tensor,
    metric: str = "mse",
    feature_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-sample reconstruction error (MSE, MAE, or Huber)."""
    diff = x_true - x_recon
    if metric == "mse":
        sq = diff.pow(2)
        if feature_weights is not None:
            sq = sq * feature_weights
        return sq.mean(dim=1)
    if metric == "mae":
        abs_err = diff.abs()
        if feature_weights is not None:
            abs_err = abs_err * feature_weights
        return abs_err.mean(dim=1)
    if metric == "huber":
        abs_err = diff.abs()
        delta = 1.0
        quad = torch.minimum(abs_err, torch.tensor(delta, device=diff.device))
        lin = abs_err - quad
        loss = 0.5 * quad.pow(2) + delta * lin
        if feature_weights is not None:
            loss = loss * feature_weights
        return loss.mean(dim=1)
    raise ValueError(f"Unknown reconstruction error metric: {metric}")
