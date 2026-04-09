import torch
import torch.nn as nn

from ultralytics.nn.modules.conv import Conv


class SpaceToDepth(nn.Module):
    """Space-to-depth with block_size=2 (H,W)/2, C*4."""

    def __init__(self, block_size=2):
        super().__init__()
        if block_size != 2:
            raise ValueError("SpaceToDepth currently supports block_size=2 only.")
        self.block_size = block_size

    def forward(self, x):
        b, c, h, w = x.shape
        if (h % 2) or (w % 2):
            # keep error explicit to avoid silent shape bugs
            raise ValueError(f"SpaceToDepth requires even H,W, got {(h, w)}.")
        x = x.view(b, c, h // 2, 2, w // 2, 2)
        x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
        return x.view(b, c * 4, h // 2, w // 2)


class SPDConv(nn.Module):
    """
    SPD-Conv downsampling block: space-to-depth + stride-1 conv.

    Intended to replace stride=2 Conv layers while preserving fine-grained information.
    """

    def __init__(self, c1, c2, k=3, act=True):
        super().__init__()
        self.s2d = SpaceToDepth(2)
        self.conv = Conv(c1 * 4, c2, k, 1, act=act)

    def forward(self, x):
        return self.conv(self.s2d(x))


class SPDDown(nn.Module):
    """
    Drop-in replacement for `DownsampleConv` (AvgPool2d + optional channel adjust).

    - Uses SPD downsample instead of pooling.
    - If channel_adjust=True, doubles channels (like original `DownsampleConv`).
    """

    def __init__(self, in_channels, channel_adjust=True):
        super().__init__()
        out_channels = in_channels * 2 if channel_adjust else in_channels
        self.op = SPDConv(in_channels, out_channels, k=3)

    def forward(self, x):
        return self.op(x)

