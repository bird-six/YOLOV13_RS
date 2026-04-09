import torch
import torch.nn as nn

from ultralytics.nn.modules.block import A2C2f


class LSK(nn.Module):
    """
    Large Selective Kernel style spatial gating.

    This is a lightweight, self-contained approximation of the LSKNet idea:
    multi-branch depthwise large-kernel context + spatial selection gate.
    """

    def __init__(self, c1, c2=None, k1=5, k2=7, d2=3, e=0.5):
        super().__init__()
        c2 = c1 if c2 is None else c2
        c_ = max(1, int(c2 * e))

        self.reduce = nn.Conv2d(c1, c_, 1, 1, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(c_)
        self.act = nn.SiLU()

        # two large-kernel depthwise branches
        self.dw1 = nn.Conv2d(c_, c_, k1, 1, k1 // 2, groups=c_, bias=False)
        pad2 = (k2 // 2) * d2
        self.dw2 = nn.Conv2d(c_, c_, k2, 1, pad2, dilation=d2, groups=c_, bias=False)

        # spatial selection gate (per-location, shared across channels)
        self.gate = nn.Sequential(
            nn.Conv2d(2, 2, 7, 1, 3, bias=True),
            nn.Sigmoid(),
        )

        self.expand = nn.Conv2d(c_, c2, 1, 1, 0, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)

        self.shortcut = c1 == c2

    def forward(self, x):
        y = self.act(self.bn1(self.reduce(x)))
        b1 = self.dw1(y)
        b2 = self.dw2(y)

        # gate from pooled branch responses
        g = torch.cat((b1.mean(1, keepdim=True), b2.mean(1, keepdim=True)), 1)
        g = self.gate(g)
        y = b1 * g[:, 0:1] + b2 * g[:, 1:2]

        y = self.bn2(self.expand(y))
        return x + y if self.shortcut else y


class A2C2f_LSK(nn.Module):
    """A2C2f followed by an LSK context block (same tensor shape)."""

    def __init__(self, c1, c2, n=1, shortcut=True, *args, **kwargs):
        super().__init__()
        self.body = A2C2f(c1, c2, n=n, shortcut=shortcut, **kwargs)
        self.lsk = LSK(c2, c2)

    def forward(self, x):
        return self.lsk(self.body(x))

