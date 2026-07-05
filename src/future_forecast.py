import torch
import pandas as pd

from dataset import WeatherDataset
from model import WeatherDiffusionModel

print("=" * 50)
print("7-DAY FUTURE WEATHER FORECAST")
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
# Take Last Sequence
# ==========================================

sequence, target = dataset[-1]

sequence = sequence.unsqueeze(0)

forecast = []

print("\nGenerating Future Weather...\n")

# ==========================================
# Forecast Next 7 Days
# ==========================================

with torch.no_grad():

    current_sequence = sequence.clone()

    for day in range(7):

        t = torch.randint(0, 1000, (1,))

        prediction = model(current_sequence, t)

        next_day = prediction[:, -1, :]

        forecast.append(next_day.squeeze().numpy())

        current_sequence = torch.cat(
            (
                current_sequence[:, 1:, :],
                next_day.unsqueeze(1)
            ),
            dim=1
        )

forecast = pd.DataFrame(
    forecast,
    columns=[
        "Temperature",
        "Humidity",
        "Wind Speed",
        "Pressure"
    ]
)

forecast.insert(
    0,
    "Forecast Day",
    range(1, 8)
)

forecast.to_csv(
    "../outputs/future_forecast.csv",
    index=False
)

print(forecast)

print("\nForecast Saved Successfully")
print("Location : ../outputs/future_forecast.csv")

print("=" * 50)
print("FUTURE FORECAST COMPLETED")
print("=" * 50)