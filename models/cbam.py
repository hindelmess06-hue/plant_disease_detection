"""CBAM (Convolutional Block Attention Module, Woo et al. 2018).
Channel attention followed by spatial attention. Output shape == input shape."""
import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    def __init__(self, c, reduction=16):
        super().__init__()
        h = max(c // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(c, h, 1, bias=False), nn.ReLU(inplace=True), nn.Conv2d(h, c, 1, bias=False)
        )

    def forward(self, x):
        avg = self.mlp(x.mean((2, 3), keepdim=True))
        mx = self.mlp(x.amax((2, 3), keepdim=True))
        return x * torch.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        a = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        return x * torch.sigmoid(self.conv(a))


class CBAM(nn.Module):
    def __init__(self, c1, kernel_size=7, reduction=16):
        super().__init__()
        self.ca = ChannelAttention(c1, reduction)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        return self.sa(self.ca(x))


def register_cbam():
    """Make 'CBAM' resolvable inside Ultralytics' YAML model parser."""
    import ultralytics.nn.tasks as tasks
    tasks.CBAM = CBAM
