import torch

from scheduler import NoiseScheduler


class ForwardDiffusion:

    def __init__(self):

        # Create Noise Scheduler
        self.scheduler = NoiseScheduler()

    # ------------------------------------
    # Add Noise to Original Data
    # ------------------------------------

    def add_noise(
        self,
        x,
        t
    ):

        # Random Gaussian Noise
        noise = torch.randn_like(x)

        # Alpha Bar for Current Timestep
        alpha_bar = self.scheduler.alpha_bar[t]

        # Reshape for Broadcasting
        while len(alpha_bar.shape) < len(x.shape):
            alpha_bar = alpha_bar.unsqueeze(-1)

        # DDPM Forward Equation
        noisy_x = (
            torch.sqrt(alpha_bar) * x
            +
            torch.sqrt(1 - alpha_bar) * noise
        )

        return noisy_x, noise


# ==========================================
# Testing
# ==========================================

if __name__ == "__main__":

    print("=" * 50)
    print("FORWARD DIFFUSION")
    print("=" * 50)

    diffusion = ForwardDiffusion()

    # Example Batch
    sample = torch.rand(8, 7, 4)

    print("\nOriginal Shape")
    print(sample.shape)

    # Random Timesteps
    t = diffusion.scheduler.sample_timesteps(
        sample.shape[0]
    )

    print("\nRandom Timesteps")
    print(t)

    noisy_sample, noise = diffusion.add_noise(
        sample,
        t
    )

    print("\nNoisy Sample Shape")
    print(noisy_sample.shape)

    print("\nNoise Shape")
    print(noise.shape)

    print("\nFirst Noisy Sequence")
    print(noisy_sample[0])