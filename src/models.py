"""EdgeAttNet architecture implemented from scratch in PyTorch.

Retains a 4-stage U-Net encoder-decoder backbone (64-128-256-512) and injects
learned structural edges at the bottleneck via an Edge Prior Module and two
stacked Edge-Guided Multi-Head Self-Attention (EG-MHSA) blocks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive 3x3 Conv-BatchNorm-ReLU blocks."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class EdgePriorModule(nn.Module):
    """Extract a learned edge prior map from the raw input image and project
    it to match the flattened bottleneck token resolution and dimensionality."""

    def __init__(self, bottleneck_channels: int) -> None:
        super().__init__()
        self.edge_conv = nn.Conv2d(1, 1, kernel_size=3, padding=1)
        self.proj = nn.Conv2d(1, bottleneck_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, target_size: tuple[int, int]) -> torch.Tensor:
        edge = torch.sigmoid(self.edge_conv(x))
        edge = F.interpolate(edge, size=target_size, mode="bilinear", align_corners=False)
        edge = self.proj(edge)
        return edge.flatten(2).transpose(1, 2)


class EGMHSA(nn.Module):
    """Edge-Guided Multi-Head Self-Attention (Q = x + E', K = x + E', V = x)."""

    def __init__(self, channels: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        assert channels % num_heads == 0, "channels must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(channels, channels)
        self.k_proj = nn.Linear(channels, channels)
        self.v_proj = nn.Linear(channels, channels)
        self.out_proj = nn.Linear(channels, channels)

        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x_flat: torch.Tensor, edge_flat: torch.Tensor) -> torch.Tensor:
        b, n, c = x_flat.shape
        residual = x_flat

        q_in = x_flat + edge_flat
        k_in = x_flat + edge_flat
        v_in = x_flat

        q = self.q_proj(q_in).reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(k_in).reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(v_in).reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = self.dropout(F.softmax(attn, dim=-1))

        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, c)
        out = self.dropout(self.out_proj(out))
        return self.norm(residual + out)


class EdgeAttNet(nn.Module):
    """U-Net with Edge Prior Module and two stacked EG-MHSA bottleneck blocks."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 64,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.enc1 = DoubleConv(in_channels, base_channels)
        self.enc2 = DoubleConv(base_channels, base_channels * 2)
        self.enc3 = DoubleConv(base_channels * 2, base_channels * 4)
        self.enc4 = DoubleConv(base_channels * 4, base_channels * 8)
        self.pool = nn.MaxPool2d(2)

        bottleneck_ch = base_channels * 8
        self.bottleneck_conv = DoubleConv(bottleneck_ch, bottleneck_ch)
        self.edge_prior = EdgePriorModule(bottleneck_ch)
        self.eg_mhsa1 = EGMHSA(bottleneck_ch, num_heads=num_heads)
        self.eg_mhsa2 = EGMHSA(bottleneck_ch, num_heads=num_heads)

        self.up4 = nn.ConvTranspose2d(bottleneck_ch, bottleneck_ch, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(bottleneck_ch * 2, bottleneck_ch)

        self.up3 = nn.ConvTranspose2d(bottleneck_ch, base_channels * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(base_channels * 8, base_channels * 4)

        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base_channels * 4, base_channels * 2)

        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base_channels * 2, base_channels)

        self.final_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_input = x
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        s4 = self.enc4(self.pool(s3))

        z = self.bottleneck_conv(self.pool(s4))
        b, c, h, w = z.shape

        edge_flat = self.edge_prior(orig_input, target_size=(h, w))
        z_flat = z.flatten(2).transpose(1, 2)
        z_flat = self.eg_mhsa1(z_flat, edge_flat)
        z_flat = self.eg_mhsa2(z_flat, edge_flat)
        z = z_flat.transpose(1, 2).reshape(b, c, h, w)

        d4 = self.dec4(torch.cat([self.up4(z), s4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), s3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), s2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), s1], dim=1))
        return self.final_conv(d1)
