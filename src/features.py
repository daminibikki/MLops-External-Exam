
import pandas as pd


def engineer_features(df):
    """
    Create reusable features for EV charging overload prediction.
    The same function will be used during training and prediction.
    """

    df = df.copy()

    df["total_charging_demand"] = (
        df["active_chargers"] * df["mean_charging_power"]
    )

    df["queue_per_charger"] = (
        df["queued_vehicles"] / df["active_chargers"]
    )

    cooling_factor = (df["cooling_efficiency"] - 45) / 55

    df["thermal_stress"] = (
        df["ambient_temperature"] * (1 - cooling_factor)
    )

    df["net_grid_demand"] = (
        df["total_charging_demand"] - df["solar_contribution"]
    )

    return df
