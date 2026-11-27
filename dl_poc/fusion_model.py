import torch
import torch.nn as nn


class MultimodalFusionModel(nn.Module):

    def __init__(
        self,
        structured_dim=5,
        audio_dim=64,
        text_dim=768
    ):
        super().__init__()

        # Structured data branch
        self.structured_branch = nn.Sequential(
            nn.Linear(structured_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        # Audio branch
        self.audio_branch = nn.Sequential(
            nn.Linear(audio_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        # Text branch
        self.text_branch = nn.Sequential(
            nn.Linear(text_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        # Fusion
        self.fusion = nn.Sequential(
            nn.Linear(32 + 32 + 64, 64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1)
        )

    def forward(
        self,
        structured,
        audio,
        text
    ):

        structured_features = self.structured_branch(
            structured
        )

        audio_features = self.audio_branch(
            audio
        )

        text_features = self.text_branch(
            text
        )

        combined = torch.cat(
            [
                structured_features,
                audio_features,
                text_features
            ],
            dim=1
        )

        output = self.fusion(combined)

        return output

    def extract_fused_features(
        self,
        structured,
        audio,
        text
    ):

        structured_features = self.structured_branch(
            structured
        )

        audio_features = self.audio_branch(
            audio
        )

        text_features = self.text_branch(
            text
        )

        return torch.cat(
            [
                structured_features,
                audio_features,
                text_features
            ],
            dim=1
        )