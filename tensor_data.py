import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

# -----------------------------------------
# Load Dataset
# -----------------------------------------
train_data = pd.read_csv("data/DailyDelhiClimateTrain_mini.csv")

# -----------------------------------------
# Remove Date Column
# -----------------------------------------
train_data = train_data.drop("date", axis=1)

# -----------------------------------------
# Normalize Dataset
# -----------------------------------------
scaler = MinMaxScaler()

normalized_data = scaler.fit_transform(train_data)

# -----------------------------------------
# Convert to Tensor
# -----------------------------------------
tensor_data = torch.tensor(normalized_data, dtype=torch.float32)

print("="*50)
print("TENSOR CONVERSION")
print("="*50)

print("\nTensor Shape")
print(tensor_data.shape)

print("\nTensor Type")
print(tensor_data.dtype)

print("\nFirst 5 Tensor Rows")
print(tensor_data[:5])