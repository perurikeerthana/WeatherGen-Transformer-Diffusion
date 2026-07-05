import matplotlib.pyplot as plt

print("=" * 50)
print("MODEL PERFORMANCE METRICS")
print("=" * 50)

# ==========================================
# Metrics (Use your latest evaluation values)
# ==========================================

metrics = {
    "MSE": 0.197623,
    "MAE": 0.302994,
    "RMSE": 0.444549
}

# ==========================================
# Plot
# ==========================================

plt.figure(figsize=(6,5))

plt.bar(
    metrics.keys(),
    metrics.values()
)

plt.title("WeatherGen Model Performance")
plt.xlabel("Metrics")
plt.ylabel("Value")

for i, value in enumerate(metrics.values()):
    plt.text(i, value + 0.01, f"{value:.3f}", ha="center")

plt.grid(axis="y")

plt.savefig("../graphs/model_metrics.png")

plt.show()

print("\nGraph Saved Successfully")
print("Location : ../graphs/model_metrics.png")

print("=" * 50)
print("METRICS COMPLETED")
print("=" * 50)