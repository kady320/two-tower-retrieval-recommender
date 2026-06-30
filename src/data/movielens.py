from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def preprocess_movielens_1m(
    raw_dir: str | Path = Path("data/raw/ml-1m"),
    processed_dir: str | Path = Path("data/processed"),
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> None:
    """
    Full preparation pipeline for MovieLens 1M:
      1. Load ratings.dat and encode user/item IDs
      2. Filter to positive interactions (rating >= 4.0)
      3. Save ratings.parquet, user_mapping.json, item_mapping.json
      4. Time-based split into train.parquet, val.parquet, test.parquet

    Saves all outputs to processed_dir.
    """
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # --- Step 1: load and encode ---
    ratings = pd.read_csv(
        raw_dir / "ratings.dat",
        sep="::",
        engine="python",
        names=["userId", "movieId", "rating", "timestamp"],
    )

    user_ids = sorted(ratings["userId"].unique())
    movie_ids = sorted(ratings["movieId"].unique())

    user_id_to_idx = {int(uid): idx for idx, uid in enumerate(user_ids)}
    movie_id_to_idx = {int(mid): idx for idx, mid in enumerate(movie_ids)}

    ratings["user_idx"] = ratings["userId"].map(user_id_to_idx)
    ratings["item_idx"] = ratings["movieId"].map(movie_id_to_idx)
    ratings["label"] = (ratings["rating"] >= 4.0).astype(int)

    # --- Step 2: filter to positive interactions ---
    ratings = ratings[ratings["label"] == 1].reset_index(drop=True)

    # --- Step 3: save processed interactions and mappings ---
    ratings[["user_idx", "item_idx", "rating", "timestamp", "label"]].to_parquet(
        processed_dir / "ratings.parquet", index=False
    )

    with open(processed_dir / "user_mapping.json", "w") as f:
        json.dump(user_id_to_idx, f)

    with open(processed_dir / "item_mapping.json", "w") as f:
        json.dump(movie_id_to_idx, f)

    print(f"Saved {len(ratings):,} positive interactions")
    print(f"Users: {len(user_id_to_idx):,} | Items: {len(movie_id_to_idx):,}")

    # --- Step 4: time-based split ---
    ratings = ratings.sort_values("timestamp").reset_index(drop=True)

    n = len(ratings)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train = ratings.iloc[:train_end].reset_index(drop=True)
    val = ratings.iloc[train_end:val_end].reset_index(drop=True)
    test = ratings.iloc[val_end:].reset_index(drop=True)

    train.to_parquet(processed_dir / "train.parquet", index=False)
    val.to_parquet(processed_dir / "val.parquet", index=False)
    test.to_parquet(processed_dir / "test.parquet", index=False)

    print(f"Split — Train: {len(train):,} | Val: {len(val):,} | Test: {len(test):,}")
