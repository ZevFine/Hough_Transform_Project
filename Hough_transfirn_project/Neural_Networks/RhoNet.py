
import torch
import torch.nn as nn


class ResidualBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.norm1 = nn.GroupNorm(8, out_channels)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False
        )

        self.norm2 = nn.GroupNorm(8, out_channels)

        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    bias=False
                ),
                nn.GroupNorm(8, out_channels)
            )
        else:
            self.shortcut = nn.Identity()

        self.pool = nn.MaxPool2d(2)

    def forward(self, x):

        residual = self.shortcut(x)

        x = torch.relu(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))

        x = torch.relu(x + residual)

        return self.pool(x)


class RhoNet(nn.Module):

    def __init__(self, max_lines=30, count_embedding_size=32):
        super().__init__()

        self.features = nn.Sequential(
            ResidualBlock(1, 32),
            ResidualBlock(32, 64),
            ResidualBlock(64, 128),
            ResidualBlock(128, 256)
        )

        self.pool = nn.AdaptiveAvgPool2d((8, 8))

        self.count_embedding = nn.Embedding(
            max_lines + 1,
            count_embedding_size
        )

        self.regressor = nn.Sequential(
            nn.Flatten(),

            nn.Linear(
                256 * 8 * 8 + count_embedding_size,
                1024
            ),
            nn.ReLU(inplace=True),
            nn.Dropout(0.30),

            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),

            nn.Linear(512, max_lines)
        )

    def forward(self, images, counts):

        features = self.features(images)

        features = self.pool(features)

        count_features = self.count_embedding(counts)

        features = torch.cat(
            (
                features.flatten(start_dim=1),
                count_features
            ),
            dim=1
        )

        return self.regressor(features)
