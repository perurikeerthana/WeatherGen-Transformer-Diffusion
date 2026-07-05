import pandas as pd
import matplotlib.pyplot as plt

print("=" * 50)
print("PLOTTING FUTURE WEATHER FORECAST")
print("=" * 50)

# Load Forecast CSV
forecast = pd.read_csv("../outputs/future_forecast.csv")

features = [
    "Temperature",
    "Humidity",
    "Wind Speed",
    "Pressure"
]

for feature in features:

    plt.figure(figsize=(8,4))

    plt.plot(
        forecast["Forecast Day"],
        forecast[feature],
        marker="o"
    )

    plt.title(f"Future {feature} Forecast")
    plt.xlabel("Forecast Day")
    plt.ylabel(feature)
    plt.grid(True)

    filename = feature.lower().replace(" ", "_")

    plt.savefig(
        f"../graphs/{filename}_forecast.png"
    )

    plt.close()

print("\nGraphs Saved Successfully!")
print("Location : ../graphs/")
print("=" * 50)