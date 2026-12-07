
import pandas as pd
from features import engineer_features

df = pd.read_csv("data/raw/ev_data_v1.csv")

result = engineer_features(df)

print("Original columns:", len(df.columns))
print("New columns:", len(result.columns))

print("\nNew features:")
print(result[[
    "total_charging_demand",
    "queue_per_charger",
    "thermal_stress",
    "net_grid_demand"
]].head())

print("\nFeature engineering successful!")
