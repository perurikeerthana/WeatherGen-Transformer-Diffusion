import torch

from model import WeatherDiffusionModel

# ===============================
# Load Model
# ===============================

model = WeatherDiffusionModel()

model.load_state_dict(
    torch.load("../saved_model/weathergen_model.pth")
)

model.eval()

print("=" * 50)
print("Model Loaded Successfully!")
print("=" * 50)

# ===============================
# Generate Random Noise
# ===============================

sample = torch.randn(5, 4)

print("\nRandom Noise")
print(sample)

# ===============================
# Reverse Diffusion
# ===============================

with torch.no_grad():

    generated_weather = model(sample)

print("\nGenerated Weather (Normalized)")
print(generated_weather)