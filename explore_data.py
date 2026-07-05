import pandas as pd
import matplotlib.pyplot as plt

# Load Training Dataset
train_data = pd.read_csv("data/DailyDelhiClimateTrain_mini.csv")

print("Dataset Loaded Successfully!")

# First 5 Rows
print(train_data.head())

# -----------------------------
# Mean Temperature
# -----------------------------
plt.figure(figsize=(10,5))
plt.plot(train_data["meantemp"])
plt.title("Mean Temperature")
plt.xlabel("Days")
plt.ylabel("Temperature")
plt.grid(True)
plt.show()

# -----------------------------
# Humidity
# -----------------------------
plt.figure(figsize=(10,5))
plt.plot(train_data["humidity"])
plt.title("Humidity")
plt.xlabel("Days")
plt.ylabel("Humidity")
plt.grid(True)
plt.show()

# -----------------------------
# Wind Speed
# -----------------------------
plt.figure(figsize=(10,5))
plt.plot(train_data["wind_speed"])
plt.title("Wind Speed")
plt.xlabel("Days")
plt.ylabel("Wind Speed")
plt.grid(True)
plt.show()

# -----------------------------
# Mean Pressure
# -----------------------------
plt.figure(figsize=(10,5))
plt.plot(train_data["meanpressure"])
plt.title("Mean Pressure")
plt.xlabel("Days")
plt.ylabel("Pressure")
plt.grid(True)
plt.show()