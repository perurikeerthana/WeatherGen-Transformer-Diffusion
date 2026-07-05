import torch
import torch.nn as nn

from positional_encoding import PositionalEncoding


class WeatherDiffusionModel(nn.Module):

    def __init__(
        self,
        sequence_length=7,
        feature_dim=4,
        hidden_dim=256,
        time_dim=128,
        num_heads=8,
        num_layers=2
    ):

        super().__init__()

        self.sequence_length = sequence_length

        # ============================
        # Time Embedding
        # ============================

        self.time_embedding = nn.Sequential(

            nn.Linear(1, time_dim),
            nn.ReLU(),

            nn.Linear(time_dim, hidden_dim)

        )

        # ============================
        # Feature Projection
        # ============================

        self.feature_projection = nn.Linear(
            feature_dim,
            hidden_dim
        )

        # ============================
        # Positional Encoding
        # ============================

        self.position = PositionalEncoding(
            d_model=hidden_dim
        )

        # ============================
        # Transformer Encoder
        # ============================

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # ============================
        # Output Layer
        # ============================

        self.output = nn.Linear(
            hidden_dim,
            feature_dim
        )

    def forward(self, x, t):

        # Feature Projection

        x = self.feature_projection(x)

        # Time Embedding

        t = t.float().unsqueeze(1) / 1000.0

        t = self.time_embedding(t)

        t = t.unsqueeze(1)

        t = t.repeat(
            1,
            self.sequence_length,
            1
        )

        # Add Time Information

        x = x + t

        # Add Position Information

        x = self.position(x)

        # Transformer

        x = self.transformer(x)

        # Predict Noise

        x = self.output(x)

        return x


# ==========================================
# Test
# ==========================================

if __name__ == "__main__":

    print("=" * 50)
    print("TRANSFORMER WEATHER DIFFUSION MODEL")
    print("=" * 50)

    model = WeatherDiffusionModel()

    sample = torch.randn(8, 7, 4)

    timestep = torch.randint(0, 1000, (8,))

    output = model(sample, timestep)

    print("\nInput Shape")
    print(sample.shape)

    print("\nOutput Shape")
    print(output.shape)

    print("\nModel Created Successfully")