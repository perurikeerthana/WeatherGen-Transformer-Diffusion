import torch
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from dataset import WeatherDataset
from model import WeatherDiffusionModel

print("=" * 50)
print("DENORMALIZATION")
print("=" * 50)

# ==========================================
# Load Training Dataset (FULL DATASET)
# ==========================================

train = pd.read_csv("../data/DailyDelhiClimateTrain.csv")

# Remove Date Column
if "date" in train.columns:
    train = train.drop("date", axis=1)

# ==========================================
# Create Scaler
# ==========================================

scaler = MinMaxScaler()
scaler.fit(train)

print("Scaler Created Successfully")

# ==========================================
# Load Dataset
# ==========================================

dataset = WeatherDataset("../data/DailyDelhiClimateTest.csv")

sequence, target = dataset[0]

sequence = sequence.unsqueeze(0)

# timestep = 0
t = torch.zeros(1, dtype=torch.long)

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

with torch.no_grad():

    prediction = model(sequence, t)

prediction = prediction.squeeze(0).numpy()

# ==========================================
# Denormalize
# ==========================================

prediction_original = scaler.inverse_transform(prediction)

# ==========================================
# Save DataFrame
# ==========================================

prediction_df = pd.DataFrame(
    prediction_original,
    columns=[
        "Temperature",
        "Humidity",
        "Wind Speed",
        "Pressure"
    ]
)

prediction_df.insert(0, "Day", range(1, len(prediction_df) + 1))

print("\nGenerated Weather (Original Scale)\n")
print(prediction_df)

prediction_df.to_csv(
    "../outputs/generated_weather_original.csv",
    index=False
)

print("\nCSV Saved Successfully")
print("Location : ../outputs/generated_weather_original.csv")

print("=" * 50)
print("DENORMALIZATION COMPLETED")
print("=" * 50)