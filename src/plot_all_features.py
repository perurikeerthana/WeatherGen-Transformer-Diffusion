import torch
import matplotlib.pyplot as plt

from dataset import WeatherDataset
from model import WeatherDiffusionModel

print("=" * 50)
print("ALL WEATHER FEATURES PLOT")
print("=" * 50)

dataset = WeatherDataset("../data/DailyDelhiClimateTest.csv")

model = WeatherDiffusionModel()
model.load_state_dict(torch.load("../saved_model/weathergen_model.pth"))
model.eval()

actual = []
predicted = []

with torch.no_grad():

    for sequence, target in dataset:

        sequence = sequence.unsqueeze(0)
        t = torch.zeros(1, dtype=torch.long)

        prediction = model(sequence, t)

        actual.append(target.numpy())
        predicted.append(prediction.squeeze(0)[-1].numpy())

actual = torch.tensor(actual).numpy()
predicted = torch.tensor(predicted).numpy()

features = [
    "Temperature",
    "Humidity",
    "Wind Speed",
    "Pressure"
]

for i in range(4):

    plt.figure(figsize=(10,5))

    plt.plot(actual[:, i], label="Actual")
    plt.plot(predicted[:, i], label="Predicted")

    plt.title(features[i])
    plt.xlabel("Samples")
    plt.ylabel(features[i])

    plt.legend()
    plt.grid(True)

    plt.savefig(f"../graphs/{features[i].replace(' ','_').lower()}.png")

    plt.close()

print("\nGraphs Saved Successfully!")
print("Location : ../graphs/")
print("=" * 50)