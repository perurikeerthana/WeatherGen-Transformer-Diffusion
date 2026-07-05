import torch
import pandas as pd

from dataset import WeatherDataset
from model import WeatherDiffusionModel

print("=" * 50)
print("WEATHER GENERATION")
print("=" * 50)

# ======================================
# Load Dataset
# ======================================

dataset = WeatherDataset("../data/DailyDelhiClimateTest.csv")

print("\nDataset Loaded Successfully")
print("Total Sequences :", len(dataset))

# ======================================
# Load Model
# ======================================

model = WeatherDiffusionModel()

model.load_state_dict(
    torch.load("../saved_model/weathergen_model.pth")
)

model.eval()

print("Model Loaded Successfully")

# ======================================
# Take First Sequence
# ======================================

sequence, target = dataset[0]

sequence = sequence.unsqueeze(0)      # (1,7,4)

# Random timestep
t = torch.randint(0, 1000, (1,))

# ======================================
# Predict
# ======================================

with torch.no_grad():

    prediction = model(sequence, t)

prediction = prediction.squeeze(0)    # (7,4)

print("\nPrediction Shape")
print(prediction.shape)

# ======================================
# Create DataFrame
# ======================================

prediction_df = pd.DataFrame(
    prediction.numpy(),
    columns=[
        "Temperature",
        "Humidity",
        "Wind Speed",
        "Pressure"
    ]
)

prediction_df.insert(
    0,
    "Day",
    range(1, len(prediction_df) + 1)
)

# ======================================
# Save CSV
# ======================================

prediction_df.to_csv(
    "../outputs/generated_weather.csv",
    index=False
)

print("\nGenerated Weather Sequence\n")
print(prediction_df)

print("\nCSV Saved Successfully")
print("Location : ../outputs/generated_weather.csv")

print("=" * 50)
print("WEATHER GENERATION COMPLETED")
print("=" * 50)