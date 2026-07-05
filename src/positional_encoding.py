import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):

    def __init__(self, d_model=256, max_len=500):

        super().__init__()

        pe = torch.zeros(max_len, d_model)

        position = torch.arange(
            0,
            max_len,
            dtype=torch.float
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0,
                d_model,
                2
            ).float() *
            (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)

        self.register_buffer("pe", pe)

    def forward(self, x):

        return x + self.pe[:, :x.size(1)]


# ==========================================
# Test
# ==========================================

if __name__ == "__main__":

    print("=" * 50)
    print("POSITIONAL ENCODING")
    print("=" * 50)

    encoding = PositionalEncoding()

    sample = torch.randn(
        8,
        7,
        256
    )

    output = encoding(sample)

    print("\nInput Shape")
    print(sample.shape)

    print("\nOutput Shape")
    print(output.shape)