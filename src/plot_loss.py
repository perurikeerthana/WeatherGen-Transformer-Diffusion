import pandas as pd
import matplotlib.pyplot as plt

print("=" * 50)
print("TRAINING LOSS VISUALIZATION")
print("=" * 50)

# Load Loss History
loss = pd.read_csv("../outputs/loss_history.csv")

print("\nLoss History Loaded Successfully")
print(loss)

# Plot Graph
plt.figure(figsize=(8,5))

plt.plot(
    loss["Epoch"],
    loss["Loss"],
    marker="o",
    linewidth=2
)

plt.title("WeatherGen Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.grid(True)

# Save Graph
plt.savefig("../graphs/loss_graph.png")

print("\nGraph Saved Successfully")
print("Location : ../graphs/loss_graph.png")

# Show Graph
plt.show()