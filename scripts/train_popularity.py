"""
Train and evaluate the popularity baseline model.
Saves metrics to checkpoints/popularity_metrics.json.
"""
import json
from pathlib import Path

import pandas as pd

from src.models.popularity import PopularityModel
from src.evaluation.metrics import evaluate_popularity


def main():
    processed_dir = Path("data/processed")
    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")

    print(f"Train: {len(train_df):,} | Val: {len(val_df):,}")

    model = PopularityModel().fit(train_df)

    print("Evaluating popularity baseline on validation set...")
    results = evaluate_popularity(model, val_df, ks=(10, 50))

    print("\nPopularity baseline — validation metrics:")
    for metric, score in results.items():
        print(f"  {metric}: {score:.4f}")

    with open(checkpoint_dir / "popularity_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved metrics to {checkpoint_dir / 'popularity_metrics.json'}")


if __name__ == "__main__":
    main()
