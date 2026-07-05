import torch


class NoiseScheduler:

    def __init__(
        self,
        timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02
    ):

        # Total Diffusion Steps
        self.timesteps = timesteps

        # Linear Beta Schedule
        self.beta = torch.linspace(
            beta_start,
            beta_end,
            timesteps
        )

        # Alpha
        self.alpha = 1.0 - self.beta

        # Alpha Bar
        self.alpha_bar = torch.cumprod(
            self.alpha,
            dim=0
        )

    # ---------------------------------
    # Get Values at Timestep
    # ---------------------------------

    def get_values(self, t):

        return (
            self.beta[t],
            self.alpha[t],
            self.alpha_bar[t]
        )

    # ---------------------------------
    # Sample Random Timesteps
    # ---------------------------------

    def sample_timesteps(
        self,
        batch_size
    ):

        return torch.randint(
            low=0,
            high=self.timesteps,
            size=(batch_size,)
        )


# =====================================
# Testing
# =====================================

if __name__ == "__main__":

    print("=" * 50)
    print("NOISE SCHEDULER")
    print("=" * 50)

    scheduler = NoiseScheduler()

    print("\nTotal Timesteps")
    print(scheduler.timesteps)

    print("\nFirst Five Beta Values")
    print(scheduler.beta[:5])

    print("\nFirst Five Alpha Values")
    print(scheduler.alpha[:5])

    print("\nFirst Five Alpha Bar Values")
    print(scheduler.alpha_bar[:5])

    print("\nRandom Timesteps")

    t = scheduler.sample_timesteps(8)

    print(t)