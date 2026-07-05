import torch
import pandas as pd

from model import WeatherDiffusionModel
from scheduler import NoiseScheduler

# ======================================
# Create Scheduler
# ======================================

scheduler = NoiseScheduler()

print("=" * 50)
print("DDPM REVERSE DIFFUSION")
print("=" * 50)

print("Timesteps :", scheduler.timesteps)

# ======================================
# Load Model
# ======================================

model = WeatherDiffusionModel()

model.load_state_dict(
    torch.load("../saved_model/weathergen_model.pth")
)

model.eval()

print("\nModel Loaded Successfully")

# ======================================
# Initial Gaussian Noise
# ======================================

x = torch.randn(1, 7, 4)

print("\nInitial Noise Shape")
print(x.shape)

print("\nStarting Reverse Diffusion...\n")

# ======================================
# Reverse Process
# ======================================

with torch.no_grad():

    for step in reversed(range(scheduler.timesteps)):

        t = torch.tensor([step])

        # Predict Noise
        predicted_noise = model(x, t)

        beta = scheduler.beta[step]
        alpha = scheduler.alpha[step]
        alpha_bar = scheduler.alpha_bar[step]

        # DDPM Reverse Equation
        x = (
            1 / torch.sqrt(alpha)
        ) * (
            x -
            ((1 - alpha) / torch.sqrt(1 - alpha_bar))
            * predicted_noise
        )

        # Add Random Noise
        if step > 0:

            noise = torch.randn_like(x)

            x = x + torch.sqrt(beta) * noise

        if step % 100 == 0:
            print(f"Timestep : {step}")

print("\nReverse Diffusion Completed")

generated = x.squeeze(0)

print("\nGenerated Shape")
print(generated.shape)

print("\nGenerated Weather")
print(generated)

# ======================================
# Save CSV
# ======================================

df = pd.DataFrame(
    generated.numpy(),
    columns=[
        "Temperature",
        "Humidity",
        "Wind Speed",
        "Pressure"
    ]
)

df.insert(0, "Day", range(1, 8))

df.to_csv(
    "../outputs/ddpm_generated_weather.csv",
    index=False
)

print("\nCSV Saved Successfully")
print("../outputs/ddpm_generated_weather.csv")

print("=" * 50)
print("DDPM REVERSE SAMPLING COMPLETED")
print("=" * 50)