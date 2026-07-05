import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

# ======================================
# Load Dataset
# ======================================

train_data = pd.read_csv("data/DailyDelhiClimateTrain_mini.csv")

# Remove date column
train_data = train_data.drop("date", axis=1)

# Normalize
scaler = MinMaxScaler()
normalized_data = scaler.fit_transform(train_data)

# Convert to Tensor
tensor_data = torch.tensor(normalized_data, dtype=torch.float32)

print("="*50)
print("FORWARD DIFFUSION")
print("="*50)

# ======================================
# Generate Gaussian Noise
# ======================================

noise = torch.randn_like(tensor_data)

print("\nOriginal Sample")

print(tensor_data[:5])

print("\nGenerated Gaussian Noise")

print(noise[:5])

# ======================================
# Add Noise
# ======================================

noisy_data = tensor_data + 0.10 * noise

print("\nNoisy Weather Data")

print(noisy_data[:5])