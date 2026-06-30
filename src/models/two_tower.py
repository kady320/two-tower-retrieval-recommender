from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoTowerModel(nn.Module):
    def __init__(self, num_users: int, num_items: int, embedding_dim: int = 64):
        super().__init__()

        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.user_embedding.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.item_embedding.weight, mean=0.0, std=0.01)

    def encode_users(self, user_ids: torch.Tensor) -> torch.Tensor:
        user_emb = self.user_embedding(user_ids)
        user_emb = F.normalize(user_emb, dim=1)
        return user_emb

    def encode_items(self, item_ids: torch.Tensor) -> torch.Tensor:
        item_emb = self.item_embedding(item_ids)
        item_emb = F.normalize(item_emb, dim=1)
        return item_emb

    def forward(
        self,
        user_ids: torch.Tensor,
        item_ids: torch.Tensor,
        neg_item_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        user_emb = self.encode_users(user_ids)
        pos_item_emb = self.encode_items(item_ids)

        if neg_item_ids is None:
            # In-batch negatives: (B, B) similarity matrix
            return user_emb @ pos_item_emb.T

        # Sampled negatives: score each positive and each negative explicitly
        B, K = neg_item_ids.shape
        neg_item_emb = self.encode_items(neg_item_ids.view(-1)).view(B, K, -1)

        pos_scores = (user_emb * pos_item_emb).sum(dim=1)            # (B,)
        neg_scores = (user_emb.unsqueeze(1) * neg_item_emb).sum(dim=-1)  # (B, K)

        return pos_scores, neg_scores