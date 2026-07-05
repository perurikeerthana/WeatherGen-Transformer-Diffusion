import torch
import torch.nn as nn


class TimeEmbedding(nn.Module):

    def __init__(self,
                 embedding_dim=128):

        super().__init__()

        self.embedding = nn.Sequential(

            nn.Linear(1, embedding_dim),
            nn.ReLU(),

            nn.Linear(
                embedding_dim,
                embedding_dim
            )

        )

    def forward(self, t):

        # Convert timestep to float
        t = t.float().unsqueeze(1)

        # Normalize between 0 and 1
        t = t / 1000.0

        return self.embedding(t)


# ==========================================
# Testing
# ==========================================

if __name__ == "__main__":

    print("=" * 50)
    print("TIME EMBEDDING")
    print("=" * 50)

    embedding = TimeEmbedding()

    # Example timesteps
    t = torch.randint(
        0,
        1000,
        (8,)
    )

    print("\nRandom Timesteps")
    print(t)

    output = embedding(t)

    print("\nEmbedding Shape")
    print(output.shape)

    print("\nFirst Embedding Vector")
    print(output[0])