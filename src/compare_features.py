
import json
import joblib
import mlflow
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    accuracy_score
)

BASE_DIR = Path(__file__).resolve().parent.parent
FEATURE_DIR = BASE_DIR / "data" / "processed" / "feature_store"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

TARGET = "curtailment_required"

# Load combined training and validation datasets
train_df = pd.concat([
    pd.read_csv(FEATURE_DIR / "v1_train_features.csv"),
    pd.read_csv(FEATURE_DIR / "v2_train_features.csv")
], ignore_index=True)

val_df = pd.concat([
    pd.read_csv(FEATURE_DIR / "v1_validation_features.csv"),
    pd.read_csv(FEATURE_DIR / "v2_validation_features.csv")
], ignore_index=True)

original_features = [
    "active_chargers",
    "mean_charging_power",
    "queued_vehicles",
    "ambient_temperature",
    "transformer_load",
    "cooling_efficiency",
    "solar_contribution",
    "peak_tariff_period"
]

feature_sets = {
    "Set_A_Original_8": original_features,

    "Set_B_Original_Plus_2": original_features + [
        "total_charging_demand",
        "queue_per_charger"
    ],

    "Set_C_All_12": original_features + [
        "total_charging_demand",
        "queue_per_charger",
        "thermal_stress",
        "net_grid_demand"
    ]
}

y_train = train_df[TARGET]
y_val = val_df[TARGET]

mlflow.set_experiment("EV_Charging_Feature_Comparison")

results = []

for feature_name, features in feature_sets.items():

    X_train = train_df[features]
    X_val = val_df[features]

    print(f"\n========== {feature_name} ==========")

    for model_name in [
        "LogisticRegression",
        "RandomForest",
        "GradientBoosting"
    ]:

        preprocessor = ColumnTransformer([
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), features)
        ])

        if model_name == "LogisticRegression":
            classifier = LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42
            )

        elif model_name == "RandomForest":
            classifier = RandomForestClassifier(
                class_weight="balanced",
                random_state=42
            )

        else:
            classifier = GradientBoostingClassifier(
                random_state=42
            )

        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("classifier", classifier)
        ])

        with mlflow.start_run(run_name=f"{feature_name}_{model_name}"):

            if model_name == "RandomForest":

                parameter_grid = {
                    "classifier__n_estimators": [100, 200],
                    "classifier__max_depth": [None, 8],
                    "classifier__min_samples_split": [2, 5]
                }

                search = GridSearchCV(
                    pipeline,
                    parameter_grid,
                    cv=3,
                    scoring="f1_macro",
                    n_jobs=-1
                )

                search.fit(X_train, y_train)

                fitted_model = search.best_estimator_

                mlflow.log_params(search.best_params_)

            else:
                fitted_model = pipeline.fit(X_train, y_train)

            predictions = fitted_model.predict(X_val)

            f1 = f1_score(y_val, predictions, average="macro")
            precision = precision_score(
                y_val, predictions, average="macro", zero_division=0
            )
            recall = recall_score(
                y_val, predictions, average="macro", zero_division=0
            )
            accuracy = accuracy_score(y_val, predictions)

            mlflow.log_param("model", model_name)
            mlflow.log_param("feature_set", feature_name)
            mlflow.log_param("feature_count", len(features))

            mlflow.log_metrics({
                "macro_f1": f1,
                "macro_precision": precision,
                "macro_recall": recall,
                "accuracy": accuracy
            })

            print(f"\nModel: {model_name}")
            print("Validation Macro F1:", round(f1, 4))
            print("Precision:", round(precision, 4))
            print("Recall:", round(recall, 4))
            print("Accuracy:", round(accuracy, 4))

            results.append({
                "model_name": model_name,
                "feature_set": feature_name,
                "features": features,
                "macro_f1": f1,
                "pipeline": fitted_model
            })

# Select the best model using validation Macro F1
best_result = max(results, key=lambda item: item["macro_f1"])

joblib.dump(
    best_result["pipeline"],
    MODEL_DIR / "best_model.pkl"
)

metadata = {
    "model_name": best_result["model_name"],
    "feature_set": best_result["feature_set"],
    "features": best_result["features"],
    "validation_macro_f1": best_result["macro_f1"]
}

with open(MODEL_DIR / "model_metadata.json", "w") as file:
    json.dump(metadata, file, indent=4)

# Save comparison results
comparison = pd.DataFrame([
    {
        "model": item["model_name"],
        "feature_set": item["feature_set"],
        "macro_f1": item["macro_f1"]
    }
    for item in results
])

comparison = comparison.sort_values(
    by="macro_f1", ascending=False
)

comparison.to_csv(
    BASE_DIR / "reports" / "feature_model_comparison.csv",
    index=False
)

print("\n========== FINAL COMPARISON ==========")
print(comparison.to_string(index=False))

print("\nBEST MODEL:", best_result["model_name"])
print("BEST FEATURE SET:", best_result["feature_set"])
print("BEST VALIDATION MACRO F1:", round(best_result["macro_f1"], 4))

print("\nBest model and metadata saved successfully!")
