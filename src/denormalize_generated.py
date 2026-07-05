import pandas as pd
from sklearn.preprocessing import MinMaxScaler

print("=" * 50)
print("DENORMALIZE GENERATED WEATHER")
print("=" * 50)

# ==========================================
# Load Training Dataset
# ==========================================

train = pd.read_csv("../data/DailyDelhiClimateTrain_mini.csv")

# Remove Date Column
train = train.drop("date", axis=1)

# ==========================================
# Create Scaler
# ==========================================

scaler = MinMaxScaler()

scaler.fit(train)

print("\nScaler Loaded Successfully")

# ==========================================
# Load Generated Weather
# ==========================================

generated = pd.read_csv(
    "../outputs/generated_weather.csv"
)

# Remove Day column if exists
if "Day" in generated.columns:
    day = generated["Day"]
    generated = generated.drop("Day", axis=1)
else:
    day = None

print("\nGenerated Weather Loaded Successfully")

# ==========================================
# Denormalize
# ==========================================

generated_original = scaler.inverse_transform(generated)

generated_original = pd.DataFrame(
    generated_original,
    columns=[
        "Temperature",
        "Humidity",
        "Wind Speed",
        "Pressure"
    ]
)

if day is not None:
    generated_original.insert(0, "Day", day)

# ==========================================
# Save CSV
# ==========================================

generated_original.to_csv(
    "../outputs/generated_weather_original.csv",
    index=False
)

print("\nOriginal Weather Values\n")
print(generated_original)

print("\nCSV Saved Successfully")
print("Location : ../outputs/generated_weather_original.csv")

print("=" * 50)
print("DENORMALIZATION COMPLETED")
print("=" * 50)