import pandas as pd

# -----------------------------
# Load Dataset
# -----------------------------
train_data = pd.read_csv("data/DailyDelhiClimateTrain_mini.csv")

print("="*50)
print("DATA PREPROCESSING")
print("="*50)

# -----------------------------
# Display Original Dataset
# -----------------------------
print("\nOriginal Dataset")
print(train_data.head())

# -----------------------------
# Remove Date Column
# -----------------------------
train_data = train_data.drop("date", axis=1)

print("\nDate Column Removed Successfully")

# -----------------------------
# Display New Dataset
# -----------------------------
print(train_data.head())

# -----------------------------
# Dataset Shape
# -----------------------------
print("\nDataset Shape")
print(train_data.shape)

# -----------------------------
# Column Names
# -----------------------------
print("\nColumns")
print(train_data.columns)

# -----------------------------
# Data Types
# -----------------------------
print("\nData Types")
print(train_data.dtypes)