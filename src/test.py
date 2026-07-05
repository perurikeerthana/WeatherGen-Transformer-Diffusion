import torch
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from model import WeatherDiffusionModel


print("=" * 50)
print("WEATHERGEN TESTING")
print("=" * 50)


# Load Test Dataset
test = pd.read_csv("../data/DailyDelhiClimateTest_mini.csv")

print("\nTest Dataset Loaded Successfully")
print("Total Samples :", len(test))


# Remove Date Column
test = test.drop("date", axis=1)


# Normalize Test Data
scaler = MinMaxScaler()

test = scaler.fit_transform(test)


# Convert to Tensor
test_tensor = torch.tensor(
    test,
    dtype=torch.float32
)


print("\nTensor Shape")
print(test_tensor.shape)


# Load Model
model = WeatherDiffusionModel()

model.load_state_dict(
    torch.load("../saved_model/weathergen_model.pth")
)

model.eval()

print("\nModel Loaded Successfully")


# Prediction
with torch.no_grad():

    prediction = model(test_tensor)


print("\nPrediction Shape")
print(prediction.shape)


print("\nFirst 5 Predictions")
print(prediction[:5])