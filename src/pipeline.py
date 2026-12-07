
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

BASE_DIR = Path(__file__).resolve().parent.parent
PYTHON = sys.executable


@task(name="Data-Splitting")
def split_data():
    run_script("split_data.py")


@task(name="Feature-Store-Creation")
def build_features():
    run_script("build_feature_store.py")


@task(name="Model-Training-and-Comparison")
def train_models():
    run_script("compare_features.py")


@task(name="MLflow-Model-Registration")
def register_model():
    run_script("register_model.py")


@task(name="Locked-Test-Evaluation")
def evaluate_model():
    run_script("evaluate_model.py")


def run_script(filename):
    script_path = BASE_DIR / "src" / filename

    if not script_path.exists():
        raise FileNotFoundError(f"Script not found: {script_path}")

    print(f"\nRunning {filename}...")

    subprocess.run(
        [PYTHON, str(script_path)],
        cwd=BASE_DIR,
        check=True
    )

    print(f"{filename} completed successfully!")


@flow(name="EV-Charging-MLOps-Pipeline")
def ev_charging_pipeline():

    print("Starting EV Charging MLOps Pipeline")

    split_data()
    build_features()
    train_models()
    register_model()
    evaluate_model()

    print("\nEV Charging MLOps Pipeline Completed!")


if __name__ == "__main__":
    ev_charging_pipeline()
