
import joblib
import pandas as pd
import mlflow

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"
DATA_DIR = BASE_DIR / "data" / "processed" / "feature_store"
REPORT_DIR = BASE_DIR / "reports"

FEATURES = [
    "active_chargers",
    "mean_charging_power",
    "queued_vehicles",
    "ambient_temperature",
    "transformer_load",
    "cooling_efficiency",
    "solar_contribution",
    "peak_tariff_period"
]

TARGET = "curtailment_required"


def evaluate(model, data, dataset_name):

    X = data[FEATURES]
    y = data[TARGET]

    predictions = model.predict(X)

    metrics = {
        "dataset": dataset_name,
        "accuracy": accuracy_score(y, predictions),
        "precision_macro": precision_score(
            y, predictions, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y, predictions, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y, predictions, average="macro", zero_division=0
        )
    }

    cm = confusion_matrix(y, predictions, labels=[0, 1])

    print(f"\n{'=' * 45}")
    print("DATASET:", dataset_name)
    print("Records:", len(data))
    print("Accuracy:", round(metrics["accuracy"], 4))
    print("Macro Precision:", round(metrics["precision_macro"], 4))
    print("Macro Recall:", round(metrics["recall_macro"], 4))
    print("Macro F1:", round(metrics["f1_macro"], 4))
    print("Confusion Matrix:\n", cm)
    print("\nClassification Report:\n")
    print(classification_report(y, predictions, zero_division=0))

    return metrics, cm


def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    model = joblib.load(MODEL_PATH)

    v1 = pd.read_csv(DATA_DIR / "v1_test_features.csv")
    v2 = pd.read_csv(DATA_DIR / "v2_test_features.csv")

    # Check required columns
    for name, data in [("V1", v1), ("V2", v2)]:
        missing = set(FEATURES + [TARGET]) - set(data.columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {missing}")

    pooled = pd.concat([v1, v2], ignore_index=True)

    datasets = [
        ("V1_Test", v1),
        ("V2_Test", v2),
        ("Pooled_Test", pooled)
    ]

    all_metrics = []

    mlflow.set_experiment("EV_Charging_Test_Evaluation")

    with mlflow.start_run(run_name="Locked_Test_Evaluation"):

        mlflow.log_param("model_name", "LogisticRegression")
        mlflow.log_param("feature_set", "Set_A_Original_8")

        for name, data in datasets:

            metrics, cm = evaluate(model, data, name)
            all_metrics.append(metrics)

            for metric_name in [
                "accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro"
            ]:
                mlflow.log_metric(
                    f"{name}_{metric_name}",
                    metrics[metric_name]
                )

            cm_df = pd.DataFrame(
                cm,
                index=["Actual_0", "Actual_1"],
                columns=["Predicted_0", "Predicted_1"]
            )

            cm_df.to_csv(
                REPORT_DIR / f"{name}_confusion_matrix.csv"
            )

    results = pd.DataFrame(all_metrics)

    results.to_csv(
        REPORT_DIR / "locked_test_metrics.csv",
        index=False
    )

    print("\nEvaluation completed!")
    print("\nSaved reports/locked_test_metrics.csv")
    print("Saved confusion matrices in reports/")


if __name__ == "__main__":
    main()
