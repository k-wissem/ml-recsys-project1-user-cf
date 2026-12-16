
import pandas as pd
from math import sqrt


def pearson_similarity(train_df, user1, user2):

    # Get ratings of the two users
    user1_ratings = train_df[train_df["user_id"] == user1][
        ["item_id", "rating"]
    ].rename(columns={"rating": "rating_user1"})

    user2_ratings = train_df[train_df["user_id"] == user2][
        ["item_id", "rating"]
    ].rename(columns={"rating": "rating_user2"})

    # Keep only movies rated by both users
    common_movies = pd.merge(
        user1_ratings,
        user2_ratings,
        on="item_id"
    )

    # At least 5 common movies are required
    if len(common_movies) < 5:
        return 0.0

    # Calculate average ratings
    mean1 = common_movies["rating_user1"].mean()
    mean2 = common_movies["rating_user2"].mean()

    # Calculate differences from the averages
    diff1 = common_movies["rating_user1"] - mean1
    diff2 = common_movies["rating_user2"] - mean2

    # Calculate numerator and denominator
    numerator = (diff1 * diff2).sum()

    denominator = (
        sqrt((diff1 ** 2).sum()) *
        sqrt((diff2 ** 2).sum())
    )

    if denominator == 0:
        return 0.0

    return numerator / denominator


def get_user_similarities(train_df, user_id):

    users = train_df["user_id"].unique()
    similarities = []

    # Compare the selected user with all other users
    for other_user in users:

        if other_user != user_id:
            similarity = pearson_similarity(
                train_df,
                user_id,
                other_user
            )

            similarities.append({
                "user_id": other_user,
                "similarity": similarity
            })

    similarities_df = pd.DataFrame(similarities)

    # Sort users by similarity
    similarities_df = similarities_df.sort_values(
        by="similarity",
        ascending=False
    )

    return similarities_df.reset_index(drop=True)


def get_top_similar_users(train_df, user_id, top_n=10):

    similarities = get_user_similarities(train_df, user_id)

    return similarities.head(top_n)
