
import numpy as np
import pandas as pd
from pathlib import Path


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)


def generate_dataset(n, seed, version):

    rng = np.random.default_rng(seed)

    # Generate independent normalized inputs
    a = rng.uniform(0, 1, n)
    b = rng.uniform(0, 1, n)
    c = rng.uniform(0, 1, n)
    d = rng.uniform(0, 1, n)
    e = rng.uniform(0, 1, n)
    f = rng.uniform(0, 1, n)
    g = rng.uniform(0, 1, n)
    h = rng.binomial(1, 0.5, n)

    # Changed conditions for V2
    if version == "V2":
        a = rng.uniform(0.25, 1, n)
        c = rng.uniform(0.25, 1, n)
        d = rng.uniform(0.25, 1, n)
        f = rng.uniform(0, 0.75, n)

    # Convert normalized inputs to physical ranges
    active = np.round(2 + a * 22).astype(int)
    power = 15 + b * 75
    queued = np.round(c * 20).astype(int)
    temperature = 20 + d * 26
    load = 20 + e * 70
    cooling = 45 + f * 55
    solar = g * 120

    # Recalculate normalized values after rounding
    a = (active - 2) / 22
    b = (power - 15) / 75
    c = queued / 20
    d = (temperature - 20) / 26
    e = (load - 20) / 70
    f = (cooling - 45) / 55
    g = solar / 120

    # Risk score
    risk = (
        0.18 * a +
        0.15 * b +
        0.12 * c +
        0.09 * d +
        0.16 * e +
        0.10 * (1 - f) +
        0.08 * (1 - g) +
        0.05 * h +
        0.16 * a * b
    )

    # Independent random noise
    noise = rng.normal(0, 0.09, n)

    # Generate target
    target = ((risk + noise) >= 0.53).astype(int)

    # Create DataFrame
    df = pd.DataFrame({
        "record_id": [f"{version}_{i+1}" for i in range(n)],
        "active_chargers": active,
        "mean_charging_power": power,
        "queued_vehicles": queued,
        "ambient_temperature": temperature,
        "transformer_load": load,
        "cooling_efficiency": cooling,
        "solar_contribution": solar,
        "peak_tariff_period": h,
        "curtailment_required": target
    })

    return df


# Main execution
if __name__ == "__main__":

    # Generate V1
    v1 = generate_dataset(800, 42, "V1")

    # Generate V2
    v2 = generate_dataset(400, 43, "V2")

    # Save CSV files
    v1.to_csv(RAW_DIR / "ev_data_v1.csv", index=False)

    v2.to_csv(RAW_DIR / "ev_data_v2.csv", index=False)

    print("V1 Dataset Shape:", v1.shape)
    print("V2 Dataset Shape:", v2.shape)

    print("\nV1 Target Distribution:")
    print(v1["curtailment_required"].value_counts())

    print("\nV2 Target Distribution:")
    print(v2["curtailment_required"].value_counts())

    print("\nBoth datasets generated successfully!")
