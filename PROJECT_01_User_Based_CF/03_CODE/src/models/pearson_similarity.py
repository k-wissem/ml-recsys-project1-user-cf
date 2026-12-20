import numpy as np
import pandas as pd
from math import sqrt
from scipy.sparse import csr_matrix


def pearson_similarity(train_df, user1, user2):
    user1_ratings = train_df[train_df["user_id"] == user1][
        ["item_id", "rating"]
    ].rename(columns={"rating": "rating_user1"})

    user2_ratings = train_df[train_df["user_id"] == user2][
        ["item_id", "rating"]
    ].rename(columns={"rating": "rating_user2"})

    common_movies = pd.merge(user1_ratings, user2_ratings, on="item_id")

    if len(common_movies) < 5:
        return 0.0

    mean1 = common_movies["rating_user1"].mean()
    mean2 = common_movies["rating_user2"].mean()

    diff1 = common_movies["rating_user1"] - mean1
    diff2 = common_movies["rating_user2"] - mean2

    numerator = (diff1 * diff2).sum()
    denominator = sqrt((diff1 ** 2).sum()) * sqrt((diff2 ** 2).sum())

    if denominator == 0:
        return 0.0

    return numerator / denominator


def get_user_similarities(train_df, user_id):
    users = train_df["user_id"].unique()
    similarities = []

    for other_user in users:
        if other_user != user_id:
            similarity = pearson_similarity(train_df, user_id, other_user)
            similarities.append({"user_id": other_user, "similarity": similarity})

    similarities_df = pd.DataFrame(similarities)
    similarities_df = similarities_df.sort_values(by="similarity", ascending=False)
    return similarities_df.reset_index(drop=True)


def get_top_similar_users(train_df, user_id, top_n=10):
    similarities = get_user_similarities(train_df, user_id)
    return similarities.head(top_n)

def compute_pearson_similarity(train_matrix: csr_matrix) -> np.ndarray:
    """Pearson similarity between all users, with significance weighting."""
    matrix = train_matrix.astype(np.float64).tocsr()
    binary = (matrix > 0).astype(np.float64)

    counts = np.asarray(binary.sum(axis=1)).ravel()
    sums = np.asarray(matrix.sum(axis=1)).ravel()
    user_means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)

    centered = matrix.copy()
    rows = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
    centered.data = centered.data - user_means[rows]

    norms = np.sqrt(centered.multiply(centered).sum(axis=1)).A1
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    inv_norms = np.where(norms > 0.0, 1.0 / safe_norms, 0.0)
    normalized = centered.multiply(inv_norms[:, None]).tocsr()
    similarity = (normalized @ normalized.T).toarray()

    common = (binary @ binary.T).toarray()
    similarity = similarity * np.minimum(common / 50.0, 1.0)

    np.clip(similarity, -1.0, 1.0, out=similarity)
    np.fill_diagonal(similarity, 0.0)
    return similarity
