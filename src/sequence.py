import pandas as pd
import torch

print("=" * 50)
print("SEQUENCE CREATION")
print("=" * 50)

# -----------------------------------
# Load Dataset
# -----------------------------------

data = pd.read_csv("../data/DailyDelhiClimateTrain_mini.csv")

print("\nDataset Loaded Successfully")

# -----------------------------------
# Remove Date Column
# -----------------------------------

data = data.drop("date", axis=1)

print("Date Column Removed")

# -----------------------------------
# Convert DataFrame to Tensor
# -----------------------------------

data = torch.tensor(
    data.values,
    dtype=torch.float32
)

print("Tensor Created")

# -----------------------------------
# Create Sequences
# -----------------------------------

sequence_length = 7

inputs = []

targets = []

for i in range(len(data) - sequence_length):

    input_sequence = data[i:i+sequence_length]

    target = data[i+sequence_length]

    inputs.append(input_sequence)

    targets.append(target)

# -----------------------------------
# Convert List to Tensor
# -----------------------------------

inputs = torch.stack(inputs)

targets = torch.stack(targets)

print("\nSequence Creation Completed")

print("\nInput Shape")
print(inputs.shape)

print("\nTarget Shape")
print(targets.shape)

print("\nFirst Input Sequence")

print(inputs[0])

print("\nFirst Target")

print(targets[0])