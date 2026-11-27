import torch
import torch.nn as nn


class HeartSoundCNN(nn.Module):

    def __init__(self):

        super().__init__()

        # ====================================================
        # CONVOLUTIONAL FEATURE EXTRACTOR
        # ====================================================

        self.features = nn.Sequential(

            # Input:
            # (batch, 1, 10000)

            nn.Conv1d(
                in_channels=1,
                out_channels=32,
                kernel_size=9,
                padding=4
            ),

            nn.BatchNorm1d(32),

            nn.ReLU(),

            nn.MaxPool1d(
                kernel_size=4
            ),


            nn.Conv1d(
                in_channels=32,
                out_channels=64,
                kernel_size=7,
                padding=3
            ),

            nn.BatchNorm1d(64),

            nn.ReLU(),

            nn.MaxPool1d(
                kernel_size=4
            ),


            nn.Conv1d(
                in_channels=64,
                out_channels=128,
                kernel_size=5,
                padding=2
            ),

            nn.BatchNorm1d(128),

            nn.ReLU(),

            nn.MaxPool1d(
                kernel_size=4
            )
        )


        # ====================================================
        # GLOBAL POOLING
        # ====================================================

        self.global_pool = nn.AdaptiveAvgPool1d(1)


        # ====================================================
        # CLASSIFIER
        # ====================================================

        self.classifier = nn.Sequential(

            nn.Linear(
                128,
                64
            ),

            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(
                64,
                1
            )
        )


    def forward(self, x):

        # Add channel dimension
        # (batch, 10000)
        # →
        # (batch, 1, 10000)

        if x.dim() == 2:
            x = x.unsqueeze(1)

        x = self.features(x)

        x = self.global_pool(x)

        x = x.squeeze(-1)

        x = self.classifier(x)

        return x


    def extract_embedding(self, x):

        """
        Returns the learned audio representation
        before the final classification layer.
        """

        if x.dim() == 2:
            x = x.unsqueeze(1)

        x = self.features(x)

        x = self.global_pool(x)

        x = x.squeeze(-1)

        embedding = self.classifier[0](x)

        embedding = self.classifier[1](embedding)

        return embedding