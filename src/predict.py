import torch
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from model import WeatherDiffusionModel

print("=" * 50)
print("WEATHER PREDICTION")
print("=" * 50)

# -----------------------------
# Load Training Dataset
# -----------------------------

train = pd.read_csv("../data/DailyDelhiClimateTrain_mini.csv")
train = train.drop("date", axis=1)

# -----------------------------
# Load Test Dataset
# -----------------------------

test = pd.read_csv("../data/DailyDelhiClimateTest_mini.csv")
dates = test["date"]

test = test.drop("date", axis=1)

print("Test Dataset Loaded Successfully")
print("Samples :", len(test))

# -----------------------------
# Normalize
# -----------------------------

scaler = MinMaxScaler()

scaler.fit(train)

test_scaled = scaler.transform(test)

test_tensor = torch.tensor(
    test_scaled,
    dtype=torch.float32
)

print("\nNormalization Completed")

# -----------------------------
# Load Model
# -----------------------------

model = WeatherDiffusionModel()

model.load_state_dict(
    torch.load("../saved_model/weathergen_model.pth")
)

model.eval()

print("Model Loaded Successfully")

# -----------------------------
# Prediction
# -----------------------------

with torch.no_grad():

    predicted_noise = model(test_tensor)

print("\nPrediction Completed")

print("\nPrediction Shape")

print(predicted_noise.shape)

print("\nFirst Five Predictions")

print(predicted_noise[:5])
