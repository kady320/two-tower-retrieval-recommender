"""
Train and evaluate the two-tower retrieval model.
Saves checkpoint and metrics to checkpoints/.

Usage:
    PYTHONPATH=. python scripts/train_two_tower.py
    PYTHONPATH=. python scripts/train_two_tower.py --epochs 20 --mode sampled
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader

from src.data.dataset import MovieLensDataset
from src.evaluation.metrics import evaluate
from src.models.two_tower import TwoTowerModel
from src.training.train_one_epoch import train_one_epoch


def parse_args():
    parser = argparse.ArgumentParser(description="Train two-tower retrieval model")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--mode", type=str, default="in_batch", choices=["in_batch", "sampled"])
    parser.add_argument("--num-negatives", type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()

    processed_dir = Path("data/processed")
    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(processed_dir / "train.parquet")
    val_df = pd.read_parquet(processed_dir / "val.parquet")

    with open(processed_dir / "user_mapping.json") as f:
        user_mapping = json.load(f)

    with open(processed_dir / "item_mapping.json") as f:
        item_mapping = json.load(f)

    num_users = len(user_mapping)
    num_items = len(item_mapping)

    print(f"Users: {num_users:,} | Items: {num_items:,}")
    print(f"Train: {len(train_df):,} | Val: {len(val_df):,}")
    print(f"Mode: {args.mode} | Epochs: {args.epochs} | Batch size: {args.batch_size} | Embedding dim: {args.embedding_dim} | LR: {args.lr}\n")

    train_dataloader = DataLoader(
        MovieLensDataset(train_df),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")

    model = TwoTowerModel(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=args.embedding_dim,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=args.lr)

    results = {}
    for epoch in range(args.epochs):
        avg_loss = train_one_epoch(
            model=model,
            dataloader=train_dataloader,
            optimizer=optimizer,
            device=device,
            mode=args.mode,
            num_items=num_items,
            num_negatives=args.num_negatives,
        )
        results = evaluate(model, val_df, device, ks=(10, 50))
        print(
            f"Epoch {epoch + 1}/{args.epochs} | loss: {avg_loss:.4f} | "
            f"Recall@10: {results['Recall@10']:.4f} | NDCG@10: {results['NDCG@10']:.4f}"
        )

    print("\nFinal validation metrics:")
    for metric, score in results.items():
        print(f"  {metric}: {score:.4f}")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_users": num_users,
            "num_items": num_items,
            "embedding_dim": args.embedding_dim,
        },
        checkpoint_dir / "two_tower.pt",
    )

    with open(checkpoint_dir / "two_tower_metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved checkpoint to {checkpoint_dir / 'two_tower.pt'}")
    print(f"Saved metrics to {checkpoint_dir / 'two_tower_metrics.json'}")


if __name__ == "__main__":
    main()
