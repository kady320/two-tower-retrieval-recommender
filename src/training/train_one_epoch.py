from __future__ import annotations

import torch
import torch.nn.functional as F
from tqdm import tqdm


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    device,
    mode: str = "in_batch",
    num_items: int | None = None,
    num_negatives: int = 10,
) -> float:
    """
    Train for one epoch.

    Args:
        mode: "in_batch" uses all other items in the batch as negatives
              (cross-entropy over BxB logits).
              "sampled" randomly samples `num_negatives` negatives per positive
              and uses BPR loss.
        num_items: total item vocab size, required when mode="sampled".
        num_negatives: number of sampled negatives per positive (sampled mode only).
    """
    if mode == "sampled" and num_items is None:
        raise ValueError("num_items must be provided when mode='sampled'")

    model.train()
    total_loss = 0.0
    total_batches = 0

    for batch in tqdm(dataloader, desc=f"Training ({mode})"):
        user_ids = batch["user"].to(device)
        item_ids = batch["movie"].to(device)

        if mode == "in_batch":
            logits = model(user_ids, item_ids)
            labels = torch.arange(len(user_ids), device=device)
            loss = F.cross_entropy(logits, labels)

        else:
            neg_item_ids = torch.randint(
                0, num_items, (len(user_ids), num_negatives), device=device
            )
            pos_scores, neg_scores = model(user_ids, item_ids, neg_item_ids)
            # BPR loss: push positive score above each negative score
            loss = -F.logsigmoid(pos_scores.unsqueeze(1) - neg_scores).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_batches += 1

    return total_loss / total_batches
