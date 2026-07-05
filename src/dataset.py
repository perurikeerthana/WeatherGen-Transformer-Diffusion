import pandas as pd
import torch

from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset


class WeatherDataset(Dataset):

    def __init__(self, csv_file):

        # =====================================
        # Load CSV File
        # =====================================

        self.data = pd.read_csv(csv_file)

        # =====================================
        # Remove Date Column
        # =====================================

        if "date" in self.data.columns:
            self.data = self.data.drop("date", axis=1)

        # =====================================
        # Normalize Dataset
        # =====================================

        self.scaler = MinMaxScaler()

        self.data = self.scaler.fit_transform(self.data)

        # =====================================
        # Convert to Tensor
        # =====================================

        self.data = torch.tensor(
            self.data,
            dtype=torch.float32
        )

        # =====================================
        # Create Sequences
        # =====================================

        self.sequence_length = 7

        self.inputs = []
        self.targets = []

        for i in range(len(self.data) - self.sequence_length):

            input_sequence = self.data[i:i + self.sequence_length]

            target = self.data[i + self.sequence_length]

            self.inputs.append(input_sequence)

            self.targets.append(target)

        self.inputs = torch.stack(self.inputs)

        self.targets = torch.stack(self.targets)

    # =====================================
    # Total Samples
    # =====================================

    def __len__(self):

        return len(self.inputs)

    # =====================================
    # Return One Sample
    # =====================================

    def __getitem__(self, index):

        return self.inputs[index], self.targets[index]


# =====================================
# Testing
# =====================================

if __name__ == "__main__":

    print("=" * 50)
    print("WEATHER DATASET")
    print("=" * 50)

    dataset = WeatherDataset(
        "../data/DailyDelhiClimateTrain_mini.csv"
    )

    print("\nDataset Loaded Successfully")

    print("\nTotal Sequences")
    print(len(dataset))

    input_sequence, target = dataset[0]

    print("\nFirst Input Sequence")
    print(input_sequence)

    print("\nInput Shape")
    print(input_sequence.shape)

    print("\nFirst Target")
    print(target)

    print("\nTarget Shape")
    print(target.shape)