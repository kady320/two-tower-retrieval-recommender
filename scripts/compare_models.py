"""
Compare validation metrics across trained models.
Reads metrics saved by train_popularity.py and train_two_tower.py.

Usage:
    PYTHONPATH=. python scripts/compare_models.py
"""
from __future__ import annotations

import json
from pathlib import Path


def load_metrics(path: Path) -> dict[str, float] | None:
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def main():
    checkpoint_dir = Path("checkpoints")

    popularity = load_metrics(checkpoint_dir / "popularity_metrics.json")
    two_tower = load_metrics(checkpoint_dir / "two_tower_metrics.json")

    if popularity is None and two_tower is None:
        print("No metrics found. Run train_popularity.py and train_two_tower.py first.")
        return

    metrics = ["Recall@10", "Recall@50", "NDCG@10", "NDCG@50"]
    col_w = 14

    header = f"{'Metric':<14}" + ("Popularity".center(col_w) if popularity else "") + ("Two-Tower".center(col_w) if two_tower else "")
    print(header)
    print("-" * len(header))

    for metric in metrics:
        row = f"{metric:<14}"
        if popularity:
            row += f"{popularity.get(metric, float('nan')):.4f}".center(col_w)
        if two_tower:
            row += f"{two_tower.get(metric, float('nan')):.4f}".center(col_w)
        print(row)


if __name__ == "__main__":
    main()
