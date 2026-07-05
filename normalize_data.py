import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# -----------------------------------
# Load Dataset
# -----------------------------------
train_data = pd.read_csv("data/DailyDelhiClimateTrain_mini.csv")

# -----------------------------------
# Remove Date Column
# -----------------------------------
train_data = train_data.drop("date", axis=1)

print("=" * 50)
print("NORMALIZATION")
print("=" * 50)

print("\nOriginal Dataset")
print(train_data.head())

# -----------------------------------
# Create Scaler
# -----------------------------------
scaler = MinMaxScaler()

# -----------------------------------
# Normalize Dataset
# -----------------------------------
normalized_data = scaler.fit_transform(train_data)

# -----------------------------------
# Convert back to DataFrame
# -----------------------------------
normalized_data = pd.DataFrame(
    normalized_data,
    columns=train_data.columns
)

print("\nNormalized Dataset")
print(normalized_data.head())

print("\nMinimum Value of Each Column")
print(normalized_data.min())

print("\nMaximum Value of Each Column")
print(normalized_data.max())