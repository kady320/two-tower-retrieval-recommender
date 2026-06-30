from __future__ import annotations

import pandas as pd


class PopularityModel:
    """
    Baseline model that recommends the globally most popular items to every user.
    Popularity is measured by interaction count in the training set.
    """

    def __init__(self):
        self.popular_items: list[int] = []

    def fit(self, train_df: pd.DataFrame) -> PopularityModel:
        item_counts = train_df["item_idx"].value_counts()
        self.popular_items = item_counts.index.tolist()
        return self

    def recommend(self, k: int) -> list[int]:
        return self.popular_items[:k]
