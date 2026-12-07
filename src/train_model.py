
import pandas as pd
import mlflow
import mlflow.sklearn

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent
FEATURE_DIR = BASE_DIR / "data" / "processed" / "feature_store"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

TARGET = "curtailment_required"

# Load training and validation data from both versions
train_df = pd.concat([
    pd.read_csv(FEATURE_DIR / "v1_train_features.csv"),
    pd.read_csv(FEATURE_DIR / "v2_train_features.csv")
], ignore_index=True)

val_df = pd.concat([
    pd.read_csv(FEATURE_DIR / "v1_validation_features.csv"),
    pd.read_csv(FEATURE_DIR / "v2_validation_features.csv")
], ignore_index=True)

# Features used by the models
features = [
    "active_chargers",
    "mean_charging_power",
    "queued_vehicles",
    "ambient_temperature",
    "transformer_load",
    "cooling_efficiency",
    "solar_contribution",
    "peak_tariff_period",
    "total_charging_demand",
    "queue_per_charger",
    "thermal_stress",
    "net_grid_demand"
]

X_train = train_df[features]
y_train = train_df[TARGET]

X_val = val_df[features]
y_val = val_df[TARGET]

# Preprocessing: fit only on training data
numeric_features = features

preprocessor = ColumnTransformer([
    ("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric_features)
])

# Three algorithms
models = {
    "LogisticRegression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "RandomForest": RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42
    ),

    "GradientBoosting": GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}

mlflow.set_experiment("EV_Charging_Overload_Prediction")

results = []

for model_name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", classifier)
    ])

    with mlflow.start_run(run_name=model_name):

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_val)

        f1 = f1_score(y_val, predictions, average="macro")
        precision = precision_score(
            y_val, predictions, average="macro", zero_division=0
        )
        recall = recall_score(
            y_val, predictions, average="macro", zero_division=0
        )
        accuracy = accuracy_score(y_val, predictions)

        mlflow.log_param("model", model_name)
        mlflow.log_param("dataset", "V1+V2")
        mlflow.log_param("feature_count", len(features))

        mlflow.log_metrics({
            "macro_f1": f1,
            "macro_precision": precision,
            "macro_recall": recall,
            "accuracy": accuracy
        })

        mlflow.log_dict(
            {"confusion_matrix": confusion_matrix(y_val, predictions).tolist()},
            "confusion_matrix.json"
        )

        print(f"\n{model_name}")
        print("Macro F1:", round(f1, 4))
        print("Macro Precision:", round(precision, 4))
        print("Macro Recall:", round(recall, 4))
        print("Accuracy:", round(accuracy, 4))
        print("Confusion Matrix:")
        print(confusion_matrix(y_val, predictions))

        results.append({
            "model_name": model_name,
            "macro_f1": f1,
            "pipeline": pipeline
        })

# Select the best model using validation macro F1 only
best_result = max(results, key=lambda item: item["macro_f1"])

best_model = best_result["pipeline"]

# Save selected fitted pipeline
import joblib

joblib.dump(best_model, MODEL_DIR / "best_model.pkl")

print("\nBEST MODEL:", best_result["model_name"])
print("BEST VALIDATION MACRO F1:", round(best_result["macro_f1"], 4))
print("\nBest model saved successfully!")
