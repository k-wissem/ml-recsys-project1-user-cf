from typing import Dict, List

import numpy as np
import pandas as pd


def build_popularity_ranking(train_df):
    """
    Rank movies according to their popularity.
    """
    popularity = train_df.groupby("item_id").agg(
        rating_count=("rating", "count"),
        average_rating=("rating", "mean"),
    )

    popularity = popularity.sort_values(
        by=["rating_count", "average_rating"],
        ascending=False,
    )

    return popularity.reset_index()


def recommend_popular_items(user_id, train_df, popularity, top_n=10):
    """
    Recommend the most popular movies that the user has not rated.
    """
    user_movies = train_df[
        train_df["user_id"] == user_id
    ]["item_id"].tolist()

    recommendations = popularity[
        ~popularity["item_id"].isin(user_movies)
    ]

    return recommendations.head(top_n)

def predict_popularity_ratings(test_df, train_df) -> np.ndarray:
    """Predict each test rating with the movie's average rating in train."""
    item_means = train_df.groupby("item_id")["rating"].mean()
    global_mean = float(train_df["rating"].mean())
    predictions = test_df["item_id"].map(item_means).fillna(global_mean)
    return predictions.to_numpy(dtype=float)


def recommend_popular_top_n(train_df, popularity, n=10, num_users=943) -> Dict[int, List[int]]:
    """Top-N popular items per user, as dict[user_id, list[item_id]]."""
    recommendations: Dict[int, List[int]] = {}
    for user_id in range(1, num_users + 1):
        recs = recommend_popular_items(user_id, train_df, popularity, top_n=n)
        recommendations[user_id] = [int(item) for item in recs["item_id"].tolist()]
    return recommendations
