import torch
import matplotlib.pyplot as plt

from dataset import WeatherDataset
from model import WeatherDiffusionModel

print("=" * 50)
print("ACTUAL vs PREDICTED WEATHER")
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

actual_temperature = []
predicted_temperature = []

with torch.no_grad():

    for sequence, target in dataset:

        sequence = sequence.unsqueeze(0)

        t = torch.zeros(1, dtype=torch.long)

        prediction = model(sequence, t)

        # Last day prediction
        pred = prediction.squeeze(0)[-1]

        actual_temperature.append(target[0].item())
        predicted_temperature.append(pred[0].item())

print("Prediction Completed")

# ==========================================
# Plot
# ==========================================

plt.figure(figsize=(12,5))

plt.plot(actual_temperature,
         label="Actual",
         linewidth=2)

plt.plot(predicted_temperature,
         label="Predicted",
         linewidth=2)

plt.title("Actual vs Predicted Temperature")

plt.xlabel("Samples")

plt.ylabel("Normalized Temperature")

plt.legend()

plt.grid(True)

plt.savefig("../graphs/actual_vs_predicted.png")

plt.show()

print("\nGraph Saved Successfully")
print("../graphs/actual_vs_predicted.png")