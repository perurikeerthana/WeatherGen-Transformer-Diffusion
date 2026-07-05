import pandas as pd

# Load Training Dataset
train_data = pd.read_csv("data/DailyDelhiClimateTrain_mini.csv")

# Load Testing Dataset
test_data = pd.read_csv("data/DailyDelhiClimateTest_mini.csv")

print("=" * 50)
print("WeatherGen Project")
print("=" * 50)

print("\nTraining Dataset Loaded Successfully!")

print("\nFirst 5 Rows:")
print(train_data.head())

print("\nLast 5 Rows:")
print(train_data.tail())

print("\nDataset Shape:")
print(train_data.shape)

print("\nColumn Names:")
print(train_data.columns)

print("\nData Types:")
print(train_data.dtypes)

print("\nDataset Information:")
train_data.info()

print("\nStatistical Summary:")
print(train_data.describe())

print("\nMissing Values:")
print(train_data.isnull().sum())

print("\nDuplicate Rows:")
print(train_data.duplicated().sum())