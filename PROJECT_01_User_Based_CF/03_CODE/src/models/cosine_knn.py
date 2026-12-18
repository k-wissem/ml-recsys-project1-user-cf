import numpy as np


def compute_cosine_similarity(train_matrix):
    # Rating matrix: rows = users, columns = items
    R = train_matrix.toarray().astype(float)

    # L2 norm for each user
    norms = np.sqrt((R ** 2).sum(axis=1))
    norms[norms == 0] = 1

    # Normalize each row, then compute the pairwise matrix product
    R_norm = R / norms[:, None]
    similarity = R_norm @ R_norm.T

    # Exclude self-similarity
    np.fill_diagonal(similarity, 0)
    return similarity


def user_means(train_matrix):
    R = train_matrix.toarray().astype(float)
    counts = (R > 0).sum(axis=1)
    means = np.zeros(R.shape[0])
    ok = counts > 0
    means[ok] = R.sum(axis=1)[ok] / counts[ok]
    return means


def predict_rating(user_idx, item_idx, train_matrix, similarity, k=20,
                   means=None, global_mean=None):
    # user_idx and item_idx are 0-based
    if means is None:
        means = user_means(train_matrix)
    if global_mean is None:
        global_mean = float(np.mean(train_matrix.data))

    my_mean = means[user_idx] if means[user_idx] > 0 else global_mean

    # Users who have rated this item
    column = train_matrix.getcol(item_idx).tocoo()
    raters = column.row
    ratings = column.data

    # Keep only neighbors with positive similarity
    sims = similarity[user_idx, raters]
    ok = sims > 0
    raters, ratings, sims = raters[ok], ratings[ok], sims[ok]

    if len(sims) == 0:
        return float(my_mean)

    # Keep the top-k most similar neighbors
    if len(sims) > k:
        top = np.argsort(-sims)[:k]
        raters, ratings, sims = raters[top], ratings[top], sims[top]

    # Mean-centered prediction: user mean + similarity-weighted deviations
    prediction = my_mean + np.sum(sims * (ratings - means[raters])) / np.sum(sims)
    return float(np.clip(prediction, 1, 5))


def predict_ratings(test_df, train_matrix, similarity, k=20):
    means = user_means(train_matrix)
    global_mean = float(np.mean(train_matrix.data))
    predictions = []

    for user_id, item_id in zip(test_df["user_id"], test_df["item_id"]):
        # Dataset IDs are 1-based, so shift to 0-based indices
        p = predict_rating(user_id - 1, item_id - 1, train_matrix,
                           similarity, k=k, means=means,
                           global_mean=global_mean)
        predictions.append(p)

    return np.array(predictions)


def recommend_top_n(train_matrix, similarity, n=10, k=20):
    R = train_matrix.toarray().astype(float)
    means = user_means(train_matrix)
    global_mean = float(np.mean(train_matrix.data))
    recommendations = {}

    for u in range(R.shape[0]):
        my_mean = means[u] if means[u] > 0 else global_mean

        # Top-k neighbors with positive similarity only
        sims = similarity[u].copy()
        sims[sims <= 0] = 0
        neighbors = np.argsort(-sims)[:k]
        neighbors = neighbors[sims[neighbors] > 0]
        neighbor_sims = sims[neighbors]

        scores = np.full(R.shape[1], -np.inf)

        if len(neighbors) > 0:
            neighbor_ratings = R[neighbors]
            rated = neighbor_ratings > 0

            # Centered ratings: neighbor rating - neighbor mean
            centered = np.where(rated, neighbor_ratings - means[neighbors][:, None], 0)

            numerator = neighbor_sims @ centered
            # Per-item denominator: sum weights only over neighbors who rated that item
            denominator = neighbor_sims @ rated.astype(float)
            counts = rated.sum(axis=0)

            ok = denominator > 0
            raw_scores = my_mean + numerator[ok] / denominator[ok]

            # Shrink low-support item scores toward the user's mean
            shrink = counts[ok] / (counts[ok] + 10)
            scores[ok] = my_mean + (raw_scores - my_mean) * shrink

        # Exclude items already seen in training
        scores[R[u] > 0] = -np.inf

        top_items = np.argsort(-scores)[:n]
        recommendations[u + 1] = [int(item) + 1 for item in top_items
                                  if np.isfinite(scores[item])]

    return recommendations
