import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import TensorDataset, DataLoader

# ===========================================
# Load Dataset
# ===========================================

train_data = pd.read_csv("data/DailyDelhiClimateTrain_mini.csv")

# ===========================================
# Remove Date Column
# ===========================================

train_data = train_data.drop("date", axis=1)

# ===========================================
# Normalize Dataset
# ===========================================

scaler = MinMaxScaler()

normalized_data = scaler.fit_transform(train_data)

# ===========================================
# Convert into Tensor
# ===========================================

tensor_data = torch.tensor(normalized_data, dtype=torch.float32)

# ===========================================
# Create Tensor Dataset
# ===========================================

dataset = TensorDataset(tensor_data)

# ===========================================
# Create DataLoader
# ===========================================

dataloader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)

print("="*50)
print("DATALOADER CREATED")
print("="*50)

print("\nTotal Samples")

print(len(dataset))

print("\nBatch Size")

print(32)

print("\nNumber of Batches")

print(len(dataloader))

print("\nFirst Batch")

for batch in dataloader:

    print(batch)

    break