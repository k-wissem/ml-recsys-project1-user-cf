from typing import Dict, List, Set

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def compute_cosine_similarity(train_matrix: csr_matrix) -> np.ndarray:
    """Calculate cosine similarity between all users from a sparse user-item matrix."""
    # Convert to dense float64 CSR format for norm and dot-product operations.
    matrix = train_matrix.astype(np.float64).tocsr()

    # Compute L2 norm for each user row: sqrt(sum(r_{u,i}^2)).
    norms = np.sqrt(matrix.multiply(matrix).sum(axis=1)).A1

    # Avoid division by zero for users with no training ratings.
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    inv_norms = np.where(norms > 0.0, 1.0 / safe_norms, 0.0)

    # Normalize each user vector and compute pairwise user similarities.
    normalized = matrix.multiply(inv_norms[:, None]).tocsr()
    similarity = (normalized @ normalized.T).toarray()

    # Clamp floating-point rounding drift and zero out self-similarity.
    np.clip(similarity, -1.0, 1.0, out=similarity)
    np.fill_diagonal(similarity, 0.0)

    return similarity


def _compute_rating_fallbacks(train_matrix: csr_matrix) -> tuple[np.ndarray, float]:
    """Compute per-user mean ratings and global mean rating from the training matrix."""
    num_users, _ = train_matrix.shape
    user_means = np.zeros(num_users, dtype=float)

    for u in range(num_users):
        ratings = train_matrix.getrow(u).data
        if len(ratings) > 0:
            user_means[u] = float(np.mean(ratings))

    all_data = train_matrix.data
    global_mean = float(np.mean(all_data)) if len(all_data) > 0 else 3.0
    return user_means, global_mean


def predict_rating(
    user_idx: int,
    item_idx: int,
    train_matrix: csr_matrix,
    similarity: np.ndarray,
    k: int = 20,
    user_means: np.ndarray | None = None,
    global_mean: float | None = None,
) -> float:
    """Predict the rating of one user (0-based) for one item (0-based)."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    num_users, num_items = train_matrix.shape
    if user_means is None or global_mean is None:
        user_means, global_mean = _compute_rating_fallbacks(train_matrix)

    if not (0 <= user_idx < num_users and 0 <= item_idx < num_items):
        return float(global_mean)

    # Prefer the target user's average rating, then fall back to global mean.
    fallback = float(user_means[user_idx]) if user_means[user_idx] > 0.0 else float(global_mean)

    # Find training users who rated this item.
    item_col = train_matrix.getcol(item_idx).tocoo()
    raters = item_col.row
    ratings = item_col.data

    if len(raters) == 0:
        return fallback

    # Keep only neighbors with strictly positive similarity.
    sims = similarity[user_idx, raters]
    valid = sims > 0.0
    sims = sims[valid]
    ratings = ratings[valid]

    if len(sims) == 0:
        return fallback

    # Select top-k most similar raters.
    if len(sims) > k:
        top = np.argpartition(-sims, k - 1)[:k]
        sims = sims[top]
        ratings = ratings[top]

    denom = float(np.sum(sims))
    if denom <= 1e-12:
        return fallback

    prediction = float(np.dot(sims, ratings) / denom)
    return float(np.clip(prediction, 1.0, 5.0))


def predict_ratings(
    test_df: pd.DataFrame,
    train_matrix: csr_matrix,
    similarity: np.ndarray,
    k: int = 20,
) -> np.ndarray:
    """Predict ratings for all (user_id, item_id) pairs in test_df (1-based IDs)."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    # Precompute fallbacks once instead of recomputing per row.
    user_means, global_mean = _compute_rating_fallbacks(train_matrix)

    user_indices = test_df["user_id"].to_numpy() - 1
    item_indices = test_df["item_id"].to_numpy() - 1

    predictions = [
        predict_rating(
            user_idx=int(u),
            item_idx=int(i),
            train_matrix=train_matrix,
            similarity=similarity,
            k=k,
            user_means=user_means,
            global_mean=global_mean,
        )
        for u, i in zip(user_indices, item_indices)
    ]

    return np.array(predictions, dtype=float)


def recommend_top_n(
    train_matrix: csr_matrix,
    similarity: np.ndarray,
    n: int = 10,
    k: int = 20,
) -> Dict[int, List[int]]:
    """Generate Top-N 1-based item recommendations for each 1-based user."""
    if n <= 0:
        raise ValueError("n must be a positive integer.")
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    num_users, num_items = train_matrix.shape
    recommendations: Dict[int, List[int]] = {}

    # Compute per-item mean rating as fallback when neighbors have no ratings for an item.
    item_counts = np.diff(train_matrix.tocsc().indptr)
    item_sums = np.asarray(train_matrix.sum(axis=0)).ravel()
    item_means = np.divide(
        item_sums,
        item_counts,
        out=np.zeros(num_items, dtype=float),
        where=item_counts > 0,
    )

    train_csr = train_matrix.tocsr()

    for u in range(num_users):
        seen_items: Set[int] = set(train_csr.getrow(u).indices.tolist())

        # Select top-k neighbors with positive similarity.
        sims = similarity[u].copy()
        sims[sims <= 0.0] = 0.0

        positive_neighbors = np.where(sims > 0.0)[0]
        neighbors = positive_neighbors[np.argsort(-sims[positive_neighbors])[:k]]


        neighbor_sims = sims[neighbors]
        denom = float(np.sum(neighbor_sims))

        if denom <= 1e-12:
            scores = item_means.copy()
        else:
            neighbor_ratings = train_csr[neighbors, :].toarray()
            scores = (neighbor_sims @ neighbor_ratings) / denom

            # Fill items unrated by the selected neighbors using item mean ratings.
            no_ratings = np.all(neighbor_ratings == 0, axis=0)
            scores[no_ratings] = item_means[no_ratings]

        # Exclude items already seen by the user in training.
        for seen_idx in seen_items:
            scores[seen_idx] = -np.inf

        top_items = np.argsort(-scores)[:n]
        recommendations[u + 1] = [
            int(item) + 1
            for item in top_items
            if np.isfinite(scores[item])
        ]

    return recommendations