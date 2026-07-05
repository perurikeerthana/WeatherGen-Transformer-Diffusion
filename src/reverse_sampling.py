import torch
import pandas as pd

from model import WeatherDiffusionModel

print("=" * 50)
print("REVERSE DIFFUSION SAMPLING")
print("=" * 50)

# ======================================
# Load Trained Model
# ======================================

model = WeatherDiffusionModel()

model.load_state_dict(
    torch.load("../saved_model/weathergen_model.pth")
)

model.eval()

print("\nModel Loaded Successfully")

# ======================================
# Start From Random Noise
# ======================================

sample = torch.randn(1, 7, 4)

print("\nInitial Noise Shape")
print(sample.shape)

# ======================================
# Reverse Sampling
# ======================================

with torch.no_grad():

    for timestep in reversed(range(0, 1000, 100)):

        t = torch.tensor([timestep])

        predicted_noise = model(sample, t)

        # Remove predicted noise
        sample = sample - 0.1 * predicted_noise

print("\nReverse Diffusion Completed")

generated = sample.squeeze(0).numpy()

# ======================================
# Save CSV
# ======================================

df = pd.DataFrame(
    generated,
    columns=[
        "Temperature",
        "Humidity",
        "Wind Speed",
        "Pressure"
    ]
)

df.insert(0, "Day", range(1, 8))

df.to_csv(
    "../outputs/reverse_generated_weather.csv",
    index=False
)

print("\nGenerated Weather\n")
print(df)

print("\nCSV Saved Successfully")
print("Location : ../outputs/reverse_generated_weather.csv")

print("=" * 50)
print("SAMPLING COMPLETED")
print("=" * 50)