import torch
from torch import nn


def double_conv(incoming, outgoing):
    return nn.Sequential(
        nn.Conv2d(incoming, outgoing, 3, padding=1), nn.BatchNorm2d(outgoing), nn.ReLU(),
        nn.Conv2d(outgoing, outgoing, 3, padding=1), nn.BatchNorm2d(outgoing), nn.ReLU(),
    )


class UNet(nn.Module):
    def __init__(self, in_channels=14):
        super().__init__()
        widths = (32, 64, 128, 256, 512)
        self.encoder = nn.ModuleList(double_conv(a, b) for a, b in zip((in_channels,) + widths, widths))
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.ModuleList(
            nn.ConvTranspose2d(a, b, 2, 2) for a, b in zip(widths[:0:-1], widths[-2::-1])
        )
        self.decoder = nn.ModuleList(double_conv(2 * b, b) for b in widths[-2::-1])
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, image):
        skips = []
        for block in self.encoder[:-1]:
            image = block(image)
            skips.append(image)
            image = self.pool(image)
        image = self.encoder[-1](image)
        for upsample, block, skip in zip(self.upsample, self.decoder, reversed(skips)):
            image = block(torch.cat((upsample(image), skip), dim=1))
        return self.head(image)
