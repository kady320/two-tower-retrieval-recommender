from __future__ import annotations

import math

import pandas as pd
import torch
from tqdm import tqdm


def recall_at_k(ranked_items: list[int], ground_truth: set[int], k: int) -> float:
    hits = len(set(ranked_items[:k]) & ground_truth)
    return hits / len(ground_truth) if ground_truth else 0.0


def ndcg_at_k(ranked_items: list[int], ground_truth: set[int], k: int) -> float:
    dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank, item in enumerate(ranked_items[:k])
        if item in ground_truth
    )
    idcg = sum(1.0 / math.log2(rank + 2) for rank in range(min(len(ground_truth), k)))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_popularity(
    model,
    val_df: pd.DataFrame,
    ks: tuple[int, ...] = (10, 50),
) -> dict[str, float]:
    """Evaluate a PopularityModel on the validation set."""
    ground_truth = val_df.groupby("user_idx")["item_idx"].apply(set).to_dict()

    top_items = model.recommend(k=max(ks))

    metrics: dict[str, list[float]] = {f"Recall@{k}": [] for k in ks}
    metrics.update({f"NDCG@{k}": [] for k in ks})

    for gt in ground_truth.values():
        for k in ks:
            metrics[f"Recall@{k}"].append(recall_at_k(top_items, gt, k))
            metrics[f"NDCG@{k}"].append(ndcg_at_k(top_items, gt, k))

    return {key: sum(vals) / len(vals) for key, vals in metrics.items()}


def evaluate(
    model,
    val_df: pd.DataFrame,
    device: torch.device,
    ks: tuple[int, ...] = (10, 50),
    batch_size: int = 256,
) -> dict[str, float]:
    """Evaluate a TwoTowerModel on the validation set."""
    model.eval()

    ground_truth = val_df.groupby("user_idx")["item_idx"].apply(set).to_dict()
    user_ids = sorted(ground_truth.keys())

    all_item_ids = torch.arange(model.item_embedding.num_embeddings, device=device)
    with torch.no_grad():
        all_item_embs = model.encode_items(all_item_ids)

    metrics: dict[str, list[float]] = {f"Recall@{k}": [] for k in ks}
    metrics.update({f"NDCG@{k}": [] for k in ks})

    for start in tqdm(range(0, len(user_ids), batch_size), desc="Evaluating"):
        batch_user_ids = user_ids[start : start + batch_size]
        user_tensor = torch.tensor(batch_user_ids, device=device)

        with torch.no_grad():
            user_embs = model.encode_users(user_tensor)

        scores = user_embs @ all_item_embs.T
        ranked = scores.argsort(dim=1, descending=True).cpu().tolist()

        for user_idx, ranked_items in zip(batch_user_ids, ranked):
            gt = ground_truth[user_idx]
            for k in ks:
                metrics[f"Recall@{k}"].append(recall_at_k(ranked_items, gt, k))
                metrics[f"NDCG@{k}"].append(ndcg_at_k(ranked_items, gt, k))

    return {key: sum(vals) / len(vals) for key, vals in metrics.items()}
