
import pandas as pd

def build_popularity_ranking(train_df):
    """
    Rank movies according to their popularity.
    """
    popularity = train_df.groupby("item_id").agg(
        rating_count=("rating", "count"),
        average_rating=("rating", "mean")
    )

    popularity = popularity.sort_values(
        by=["rating_count", "average_rating"],
        ascending=False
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
