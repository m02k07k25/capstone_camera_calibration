"""Dilated temporal convolution model for IMU-to-SMPL24 rotations."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from capstone_imu.core.imu_smpl24 import INPUT_SIZE, JOINT_COUNT, OUTPUT_SIZE, ROTATION_SIZE


DEFAULT_DILATIONS = (1, 2, 4, 8, 16, 32)


def _group_count(channels: int) -> int:
    """Choose a GroupNorm group count that divides the channel count."""
    return max(group for group in range(1, min(8, channels) + 1) if channels % group == 0)


class TemporalResidualBlock(nn.Module):
    """Two same-length temporal convolutions with a residual connection."""

    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.GroupNorm(_group_count(channels), channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.GroupNorm(_group_count(channels), channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return F.gelu(value + self.layers(value))


class IMUSMPL24TCN(nn.Module):
    """Map [batch,time,96] virtual-IMU features to [batch,time,24,6] rotations.

    The symmetric dilated convolutions use both past and future context, like the
    bidirectional LSTM baseline. With the default six dilation levels and a
    kernel size of three, the receptive field is 253 frames, covering a full
    250-frame (five-second) training window.
    """

    architecture = "imu_smpl24_dilated_tcn_6d"

    def __init__(
        self,
        input_size: int = INPUT_SIZE,
        channels: int = 128,
        dropout: float = 0.2,
        dilations: tuple[int, ...] = DEFAULT_DILATIONS,
    ) -> None:
        super().__init__()
        dilations = tuple(int(value) for value in dilations)
        if input_size != INPUT_SIZE:
            raise ValueError(f"Expected {INPUT_SIZE} IMU features, got {input_size}")
        if channels <= 0:
            raise ValueError("channels must be positive")
        if not dilations or any(value <= 0 for value in dilations):
            raise ValueError("dilations must contain positive integers")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.input_projection = nn.Conv1d(input_size, channels, kernel_size=1)
        self.blocks = nn.Sequential(
            *(TemporalResidualBlock(channels, dilation, dropout) for dilation in dilations)
        )
        self.output_projection = nn.Conv1d(channels, OUTPUT_SIZE, kernel_size=1)
        self.channels = channels
        self.dropout = dropout
        self.dilations = dilations

        nn.init.xavier_uniform_(self.output_projection.weight, gain=0.05)
        with torch.no_grad():
            identity_6d = torch.tensor((1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
            self.output_projection.bias.copy_(identity_6d.repeat(JOINT_COUNT))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or features.shape[-1] != INPUT_SIZE:
            raise ValueError(f"Expected input [batch, time, {INPUT_SIZE}], got {tuple(features.shape)}")
        value = features.transpose(1, 2)
        value = self.input_projection(value)
        value = self.blocks(value)
        value = self.output_projection(value).transpose(1, 2)
        return value.reshape(features.shape[0], features.shape[1], JOINT_COUNT, ROTATION_SIZE)
