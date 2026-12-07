
import pandas as pd
from pathlib import Path
from features import engineer_features

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
FEATURE_DIR = PROCESSED_DIR / "feature_store"

FEATURE_DIR.mkdir(parents=True, exist_ok=True)

for version in ["v1", "v2"]:

    for split in ["train", "validation", "test"]:

        input_file = PROCESSED_DIR / f"{version}_{split}.csv"

        df = pd.read_csv(input_file)

        featured_df = engineer_features(df)

        output_file = FEATURE_DIR / f"{version}_{split}_features.csv"

        featured_df.to_csv(output_file, index=False)

        print(
            f"{version.upper()} {split}: "
            f"{featured_df.shape[0]} rows, "
            f"{featured_df.shape[1]} columns"
        )

print("\nFeature store created successfully!")
