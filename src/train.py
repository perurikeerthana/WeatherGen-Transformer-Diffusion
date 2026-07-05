import os
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd

from torch.utils.data import DataLoader

from dataset import WeatherDataset
from diffusion import ForwardDiffusion
from model import WeatherDiffusionModel

print("=" * 50)
print("WEATHERGEN TRAINING")
print("=" * 50)

# ==========================================
# Device
# ==========================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device :", device)

# ==========================================
# Create folders
# ==========================================

os.makedirs("../saved_model", exist_ok=True)
os.makedirs("../outputs", exist_ok=True)

# ==========================================
# Dataset
# ==========================================

dataset = WeatherDataset(
    "../data/DailyDelhiClimateTrain.csv"
)

dataloader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)

print("\nDataset Loaded Successfully")
print("Total Sequences :", len(dataset))
print("Total Batches :", len(dataloader))

# ==========================================
# Forward Diffusion
# ==========================================

diffusion = ForwardDiffusion()

print("\nForward Diffusion Created")

# ==========================================
# Model
# ==========================================

model = WeatherDiffusionModel().to(device)

print("Model Created Successfully")

# ==========================================
# Loss
# ==========================================

criterion = nn.MSELoss()

# ==========================================
# Optimizer
# ==========================================

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

print("Optimizer : Adam")

# ==========================================
# Training Settings
# ==========================================

epochs = 100

loss_history = []

best_loss = float("inf")

print("\n" + "=" * 50)
print("TRAINING STARTED")
print("=" * 50)

# ==========================================
# Training Loop
# ==========================================

for epoch in range(epochs):

    model.train()

    total_loss = 0.0

    for x, target in dataloader:

        x = x.to(device)

        # Random timestep
        t = diffusion.scheduler.sample_timesteps(
            x.shape[0]
        ).to(device)

        # Add Gaussian Noise
        noisy_x, actual_noise = diffusion.add_noise(
            x,
            t
        )

        noisy_x = noisy_x.to(device)
        actual_noise = actual_noise.to(device)

        # Predict Noise
        predicted_noise = model(
            noisy_x,
            t
        )

        # Loss
        loss = criterion(
            predicted_noise,
            actual_noise
        )

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)

    loss_history.append(avg_loss)

    print(
        f"Epoch {epoch+1:03d}/{epochs} | Loss : {avg_loss:.6f}"
    )

    # Save Best Model
    if avg_loss < best_loss:

        best_loss = avg_loss

        torch.save(
            model.state_dict(),
            "../saved_model/weathergen_model.pth"
        )

        print("Best Model Saved")

# ==========================================
# Save Loss CSV
# ==========================================

loss_df = pd.DataFrame({

    "Epoch": list(range(1, epochs + 1)),
    "Loss": loss_history

})

loss_df.to_csv(
    "../outputs/loss_history.csv",
    index=False
)

# ==========================================
# Training Summary
# ==========================================

print("\n" + "=" * 50)
print("TRAINING COMPLETED")
print("=" * 50)

print(f"Best Loss : {best_loss:.6f}")

print("\nModel Saved Successfully")
print("../saved_model/weathergen_model.pth")

print("\nLoss History Saved Successfully")
print("../outputs/loss_history.csv")

print("=" * 50)

print("\nLast 10 Epochs")

for epoch, loss in zip(
    range(max(1, epochs - 9), epochs + 1),
    loss_history[-10:]
):

    print(
        f"Epoch {epoch:03d} : {loss:.6f}"
    )

print("\nProject Training Finished Successfully!")
print("=" * 50)