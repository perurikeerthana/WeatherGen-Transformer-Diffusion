import torch
import pandas as pd
import numpy as np

from sklearn.metrics import mean_squared_error, mean_absolute_error

from model import WeatherDiffusionModel
from dataset import WeatherDataset

print("=" * 50)
print("WEATHERGEN MODEL EVALUATION")
print("=" * 50)

# ==========================================
# Load Test Dataset
# ==========================================

dataset = WeatherDataset("../data/DailyDelhiClimateTest.csv")

print("\nTest Dataset Loaded Successfully")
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

predictions = []
targets = []

with torch.no_grad():

    for x, y in dataset:

        # Batch Dimension
        x = x.unsqueeze(0)

        # Random timestep
        t = torch.randint(
            0,
            1000,
            (1,)
        )

        # Prediction
        pred = model(x, t)

        # Convert from sequence prediction to next-day prediction
        pred = pred[:, -1, :]

        predictions.append(
            pred.squeeze(0).cpu().numpy()
        )

        targets.append(
            y.cpu().numpy()
        )

predictions = np.array(predictions)
targets = np.array(targets)

print("\nPrediction Completed")

# ==========================================
# Metrics
# ==========================================

mse = mean_squared_error(targets, predictions)
mae = mean_absolute_error(targets, predictions)
rmse = np.sqrt(mse)

print("\nEvaluation Metrics")
print("-------------------------")
print(f"MSE  : {mse:.6f}")
print(f"MAE  : {mae:.6f}")
print(f"RMSE : {rmse:.6f}")

# ==========================================
# Comparison Table
# ==========================================

comparison = pd.DataFrame({

    "Actual Temp": targets[:, 0],
    "Pred Temp": predictions[:, 0],

    "Actual Humidity": targets[:, 1],
    "Pred Humidity": predictions[:, 1],

    "Actual Wind": targets[:, 2],
    "Pred Wind": predictions[:, 2],

    "Actual Pressure": targets[:, 3],
    "Pred Pressure": predictions[:, 3]

})

print("\nFirst Five Predictions\n")
print(comparison.head())