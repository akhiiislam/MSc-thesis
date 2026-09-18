"""PulmoX-Net method-reproduction architecture.

Wu et al. (2026), doi:10.3389/fmed.2026.1836121, define PulmoX-Net as an
Xception backbone followed by Squeeze-and-Excitation (SE) channel attention,
global average pooling, dropout, and a nine-class softmax classifier.  The
paper does not release source code or a layer-by-layer specification; this is
a transparent PyTorch implementation of the published architectural contract,
not a claim of access to the authors' original program.

``forward`` returns *logits*.  This is deliberate: ``CrossEntropyLoss``
applies softmax internally during training.  Apply ``torch.softmax`` only
when probabilities are required for evaluation or presentation.
"""

from __future__ import annotations

import torch
from torch import nn


PULMOXNET_INPUT_SIZE = 299
PULMOXNET_NUM_CLASSES = 9


class SeparableConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.pointwise(self.depthwise(x)))


class XceptionBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, repetitions: int, stride: int = 1, start_relu: bool = True) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels = in_channels
        for index in range(repetitions):
            if index > 0 or start_relu:
                layers.append(nn.ReLU(inplace=True))
            layers.append(SeparableConv2d(channels, out_channels))
            channels = out_channels
        if stride != 1:
            layers.append(nn.MaxPool2d(3, stride=stride, padding=1))
        self.rep = nn.Sequential(*layers)
        self.skip = (
            nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False), nn.BatchNorm2d(out_channels))
            if in_channels != out_channels or stride != 1
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rep(x) + self.skip(x)


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        reduced_channels = max(1, channels // reduction)
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced_channels, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.attention(x)


class PulmoXNet(nn.Module):
    """Xception-SE classifier described for the nine-class CXR benchmark.

    The backbone follows the entry, three downsampling, eight middle-flow, and
    exit-flow layout of Xception.  Its final 2,048-channel feature map is
    recalibrated by SE attention before global average pooling and the
    classifier.  This is the architecture to use as the fixed thesis baseline;
    improvements belong in separate model classes and experiment runs.
    """

    def __init__(self, num_classes: int = PULMOXNET_NUM_CLASSES, dropout: float = 0.5) -> None:
        super().__init__()
        self.entry = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )
        self.block1 = XceptionBlock(64, 128, repetitions=2, stride=2, start_relu=False)
        self.block2 = XceptionBlock(128, 256, repetitions=2, stride=2)
        self.block3 = XceptionBlock(256, 728, repetitions=2, stride=2)
        self.middle = nn.Sequential(*[XceptionBlock(728, 728, repetitions=3) for _ in range(8)])
        self.exit_block = XceptionBlock(728, 1024, repetitions=2, stride=2)
        self.exit = nn.Sequential(
            nn.ReLU(inplace=True), SeparableConv2d(1024, 1536), nn.ReLU(inplace=True), SeparableConv2d(1536, 2048)
        )
        self.se = SEBlock(2048, reduction=16)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2048, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the SE-recalibrated final convolutional feature map."""
        x = self.entry(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.middle(x)
        x = self.exit_block(x)
        return self.se(self.exit(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return unnormalised class scores for a batch of RGB CXR tensors."""
        x = self.forward_features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(self.dropout(x))
