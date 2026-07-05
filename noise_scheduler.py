import torch

print("="*50)
print("NOISE SCHEDULER")
print("="*50)

# -----------------------------------
# Number of Diffusion Steps
# -----------------------------------

timesteps = 1000

# -----------------------------------
# Beta Schedule
# -----------------------------------

beta = torch.linspace(
    0.0001,
    0.02,
    timesteps
)

# -----------------------------------
# Alpha
# -----------------------------------

alpha = 1 - beta

# -----------------------------------
# Alpha Bar
# -----------------------------------

alpha_bar = torch.cumprod(alpha, dim=0)

print("\nTotal Timesteps")
print(timesteps)

print("\nFirst 10 Beta Values")
print(beta[:10])

print("\nFirst 10 Alpha Values")
print(alpha[:10])

print("\nFirst 10 Alpha Bar Values")
print(alpha_bar[:10])

print("\nLast Alpha Bar Value")
print(alpha_bar[-1])