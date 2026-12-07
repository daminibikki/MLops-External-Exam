
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


for version in ["v1", "v2"]:

    # Load raw dataset
    df = pd.read_csv(
        RAW_DIR / f"ev_data_{version}.csv"
    )

    # First split: 60% training, 40% remaining
    train, remaining = train_test_split(
        df,
        test_size=0.40,
        random_state=21,
        stratify=df["curtailment_required"]
    )

    # Second split: 20% validation, 20% test
    validation, test = train_test_split(
        remaining,
        test_size=0.50,
        random_state=21,
        stratify=remaining["curtailment_required"]
    )

    # Save datasets
    train.to_csv(
        PROCESSED_DIR / f"{version}_train.csv",
        index=False
    )

    validation.to_csv(
        PROCESSED_DIR / f"{version}_validation.csv",
        index=False
    )

    test.to_csv(
        PROCESSED_DIR / f"{version}_test.csv",
        index=False
    )

    print(f"\n{version.upper()} DATASET")
    print("Training:", len(train))
    print("Validation:", len(validation))
    print("Test:", len(test))

print("\nAll datasets split successfully!")
