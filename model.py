import torch
import torch.nn as nn


class WeatherDiffusionModel(nn.Module):

    def __init__(
        self,
        sequence_length=7,
        input_dim=4,
        time_dim=128,
        hidden_dim=256
    ):

        super().__init__()

        self.sequence_length = sequence_length
        self.input_dim = input_dim

        # Time Embedding
        self.time_embedding = nn.Sequential(

            nn.Linear(1, time_dim),
            nn.ReLU(),
            nn.Linear(time_dim, time_dim)

        )

        feature_size = sequence_length * input_dim

        # Main Network
        self.network = nn.Sequential(

            nn.Linear(feature_size + time_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, input_dim)

        )

    def forward(self, x, t):

        batch_size = x.size(0)

        # Flatten sequence
        x = x.reshape(batch_size, -1)

        # Time Embedding
        t = t.float().unsqueeze(1) / 1000.0
        t_emb = self.time_embedding(t)

        # Combine
        x = torch.cat([x, t_emb], dim=1)

        return self.network(x)


# ==========================================
# Test
# ==========================================

if __name__ == "__main__":

    model = WeatherDiffusionModel()

    x = torch.randn(8, 7, 4)

    t = torch.randint(
        0,
        1000,
        (8,)
    )

    out = model(x, t)

    print("=" * 50)
    print("WEATHER DIFFUSION MODEL")
    print("=" * 50)

    print("Input Shape :", x.shape)
    print("Output Shape :", out.shape)