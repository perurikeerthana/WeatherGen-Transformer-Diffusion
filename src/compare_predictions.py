import torch
import pandas as pd

from dataset import WeatherDataset
from model import WeatherDiffusionModel

print("=" * 50)
print("COMPARE ACTUAL VS PREDICTED")
print("=" * 50)

# ==========================================
# Load Dataset
# ==========================================

dataset = WeatherDataset("../data/DailyDelhiClimateTest.csv")

print("\nDataset Loaded Successfully")
print("Total Sequences :", len(dataset))

# ==========================================
# Load Model
# ==========================================

model = WeatherDiffusionModel()

model.load_state_dict(
    torch.load("../saved_model/weathergen_model.pth")
)

model.eval()

print("Model Loaded Successfully")

# ==========================================
# Prediction
# ==========================================

actual_data = []
predicted_data = []

with torch.no_grad():

    for sequence, target in dataset:

        sequence = sequence.unsqueeze(0)

        t = torch.zeros(1, dtype=torch.long)

        prediction = model(sequence, t)

        prediction = prediction.squeeze(0)

        actual = target.numpy()
        predicted = prediction[-1].numpy()

        actual_data.append(actual)
        predicted_data.append(predicted)

# ==========================================
# Create DataFrame
# ==========================================

comparison = pd.DataFrame({

    "Actual Temperature": [x[0] for x in actual_data],
    "Predicted Temperature": [x[0] for x in predicted_data],

    "Actual Humidity": [x[1] for x in actual_data],
    "Predicted Humidity": [x[1] for x in predicted_data],

    "Actual Wind Speed": [x[2] for x in actual_data],
    "Predicted Wind Speed": [x[2] for x in predicted_data],

    "Actual Pressure": [x[3] for x in actual_data],
    "Predicted Pressure": [x[3] for x in predicted_data]

})

comparison.to_csv(
    "../outputs/comparison.csv",
    index=False
)

print("\nComparison CSV Saved Successfully")
print("Location : ../outputs/comparison.csv")

print("\nFirst Five Rows\n")
print(comparison.head())

print("\n" + "=" * 50)
print("COMPARISON COMPLETED")
print("=" * 50)