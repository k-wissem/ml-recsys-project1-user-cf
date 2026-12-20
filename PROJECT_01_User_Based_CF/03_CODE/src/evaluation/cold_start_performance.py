import numpy as np
import pandas as pd

from src.data.movielens_loader import load_split_sparse
from src.models.cosine_knn import (
    compute_cosine_similarity,
    predict_ratings,
    recommend_top_n,
)
from src.evaluation.cold_start import identify_cold_start_users
from src.evaluation.metrics import compute_rmse_mae, compute_ranking_metrics

# Corrected: no personal absolute path. None = the loader resolves the
# relative dataset folder (works on the teacher's computer too).
DATA_DIR = None
K = 20
# Corrected: <5 ratings gives 1, 0, 0, 0, 0 users on u1-u5, so the
# performance comparison uses <30 (272-295 users). Keep <5 only as the
# PDF definition reported by cold_start.py.
COLD_START_PERFORMANCE_THRESHOLD = 30


def analyze_cold_start_performance(data_dir=DATA_DIR):
    results = []

    for split in ["u1", "u2", "u3", "u4", "u5"]:
        print(f"\nAnalyzing split: {split}")

        data = load_split_sparse(data_dir=data_dir, split=split)

        train_df = data["train_df"]
        test_df = data["test_df"]
        train_matrix = data["train_matrix"]

        cold_users = set(
            identify_cold_start_users(
                train_df, threshold=COLD_START_PERFORMANCE_THRESHOLD
            ).index
        )

        similarity = compute_cosine_similarity(train_matrix)

        predictions = predict_ratings(
            test_df,
            train_matrix,
            similarity,
            k=K,
        )

        user_ids = test_df["user_id"].to_numpy()
        y_true = test_df["rating"].to_numpy(dtype=float)

        cold_mask = np.isin(user_ids, list(cold_users))
        other_mask = ~cold_mask

        recommendations = recommend_top_n(
            train_matrix,
            similarity,
            n=10,
            k=K,
        )

        # Ranking metrics for cold-start users.
        if cold_mask.any():
            cold_ranking = compute_ranking_metrics(
                test_df.loc[cold_mask],
                recommendations,
                k=10,
            )
        else:
            cold_ranking = {
                "recall@10": np.nan,
                "ndcg@10": np.nan,
            }

        # Ranking metrics for other users.
        if other_mask.any():
            other_ranking = compute_ranking_metrics(
                test_df.loc[other_mask],
                recommendations,
                k=10,
            )
        else:
            other_ranking = {
                "recall@10": np.nan,
                "ndcg@10": np.nan,
            }

        # Rating prediction metrics for cold-start users.
        if cold_mask.any():
            cold_metrics = compute_rmse_mae(
                y_true[cold_mask],
                predictions[cold_mask],
            )
        else:
            cold_metrics = {"rmse": np.nan, "mae": np.nan}

        # Rating prediction metrics for other users.
        if other_mask.any():
            other_metrics = compute_rmse_mae(
                y_true[other_mask],
                predictions[other_mask],
            )
        else:
            other_metrics = {"rmse": np.nan, "mae": np.nan}

        results.append({
            "Split": split,
            "Cold Users": len(cold_users),
            "Cold Test Rows": int(cold_mask.sum()),
            "Cold RMSE": cold_metrics["rmse"],
            "Cold MAE": cold_metrics["mae"],
            "Other RMSE": other_metrics["rmse"],
            "Other MAE": other_metrics["mae"],
            "Cold Recall@10": cold_ranking["recall@10"],
            "Cold nDCG@10": cold_ranking["ndcg@10"],
            "Other Recall@10": other_ranking["recall@10"],
            "Other nDCG@10": other_ranking["ndcg@10"],
        })

    return pd.DataFrame(results)


if __name__ == "__main__":
    results = analyze_cold_start_performance()

    print("\nCold-Start Performance Results")
    print(results.to_string(index=False))

