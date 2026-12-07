
import json
import joblib
import mlflow
import mlflow.sklearn

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"

EXPERIMENT_NAME = "EV_Charging_Overload_Prediction"
REGISTERED_MODEL_NAME = "EV_Charging_Overload_Model"


def main():

    # Verify required files
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata not found: {METADATA_PATH}")

    # Load saved model and metadata
    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r") as file:
        metadata = json.load(file)

    print("Model loaded successfully!")
    print("Metadata:", metadata)

    # Set MLflow experiment
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="Best_Model_Registration") as run:

        # Track model information
        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("feature_set", "Set_A_Original_8")
        mlflow.log_param("dataset_version", "V1+V2")
        
        # Log metadata as an artifact
        mlflow.log_dict(metadata, "model_metadata.json")

        # Log the fitted model and register it
        mlflow.sklearn.log_model(
    sk_model=model,
    name="model",
    registered_model_name=REGISTERED_MODEL_NAME,
    skops_trusted_types=["numpy.dtype"]
)

        print("\nModel registered successfully!")
        print("Registered model:", REGISTERED_MODEL_NAME)
        print("Run ID:", run.info.run_id)

    print("\nMLflow registration completed!")


if __name__ == "__main__":
    main()
