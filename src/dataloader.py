import torch
from torch.utils.data import DataLoader

from dataset import WeatherDataset


# ==========================================
# Create DataLoader Function
# ==========================================

def create_dataloader(
    csv_file,
    batch_size=32,
    shuffle=True
):

    dataset = WeatherDataset(csv_file)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle
    )

    return dataloader


# ==========================================
# Testing
# ==========================================

if __name__ == "__main__":

    print("=" * 50)
    print("WEATHERGEN DATALOADER")
    print("=" * 50)

    loader = create_dataloader(
        "../data/DailyDelhiClimateTrain_mini.csv"
    )

    print("\nDataLoader Created Successfully")

    print("\nBatch Size")
    print(loader.batch_size)

    print("\nTotal Batches")
    print(len(loader))

    # First Batch
    inputs, targets = next(iter(loader))

    print("\nInput Batch Shape")
    print(inputs.shape)

    print("\nTarget Batch Shape")
    print(targets.shape)

    print("\nFirst Sequence")
    print(inputs[0])

    print("\nFirst Target")
    print(targets[0])