from typing import Dict, List, Set

import numpy as np
import pandas as pd


def compute_rmse_mae(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute Root Mean Squared Error (RMSE) and Mean Absolute Error (MAE)."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    errors = y_true_arr - y_pred_arr

    return {
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "mae": float(np.mean(np.abs(errors))),
    }


def compute_ranking_metrics(
    test_df: pd.DataFrame,
    recommendations: Dict[int, List[int]],
    k: int = 10,
    relevance_threshold: float = 4.0,
) -> Dict[str, float]:
    """Compute Recall@K and nDCG@K."""
    recalls = []
    ndcgs = []

    for user_id, group in test_df.groupby("user_id"):
        # Get relevant items from the test data.
        relevant_items = set(
            group.loc[
                group["rating"] >= relevance_threshold, "item_id"
            ].astype(int)
        )

        if len(relevant_items) == 0:
            continue

        # Get the recommended items for this user (deduplicated).
        recommended_items = list(dict.fromkeys(
            recommendations.get(int(user_id), [])
        ))[:k]

        hits = sum(
            1 for item in recommended_items if item in relevant_items
        )
        recall = hits / len(relevant_items)
        recalls.append(recall)

        dcg = sum(
            1.0 / np.log2(rank + 2)
            for rank, item in enumerate(recommended_items)
            if item in relevant_items
        )

        ideal_hits = min(len(relevant_items), k)

        idcg = sum(
            1.0 / np.log2(rank + 2)
            for rank in range(ideal_hits)
        )

        ndcg = dcg / idcg if idcg > 0 else 0.0
        ndcgs.append(ndcg)

    return {
        f"recall@{k}": float(np.mean(recalls)) if recalls else float("nan"),
        f"ndcg@{k}": float(np.mean(ndcgs)) if ndcgs else float("nan"),
    }

def evaluate_models(data_dir=None, splits=("u1", "u2", "u3", "u4", "u5"),
                    k_values=(10, 20, 40, 60)) -> pd.DataFrame:
    """Evaluate Pearson, cosine and popularity on the official splits."""
    from src.data.movielens_loader import load_split_sparse
    from src.models.cosine_knn import (
        compute_cosine_similarity,
        predict_ratings,
        recommend_top_n,
    )
    from src.models.pearson_similarity import compute_pearson_similarity
    from src.evaluation.popularity_baseline import (
        build_popularity_ranking,
        predict_popularity_ratings,
        recommend_popular_top_n,
    )

    results = []

    for split in splits:
        data = load_split_sparse(data_dir=data_dir, split=split)
        train_df, test_df = data["train_df"], data["test_df"]
        train_matrix = data["train_matrix"]
        y_true = test_df["rating"].to_numpy(dtype=float)

        similarities = {
            "pearson": compute_pearson_similarity(train_matrix),
            "cosine": compute_cosine_similarity(train_matrix),
        }

        for model, similarity in similarities.items():
            for k in k_values:
                predictions = predict_ratings(test_df, train_matrix, similarity, k=k)
                rating_metrics = compute_rmse_mae(y_true, predictions)
                recommendations = recommend_top_n(train_matrix, similarity, n=10, k=k)
                ranking_metrics = compute_ranking_metrics(test_df, recommendations, k=10)
                results.append({
                    "Split": split,
                    "Model": model,
                    "k": k,
                    "RMSE": rating_metrics["rmse"],
                    "MAE": rating_metrics["mae"],
                    "Recall@10": ranking_metrics["recall@10"],
                    "nDCG@10": ranking_metrics["ndcg@10"],
                })

        # Popularity baseline (no k).
        popularity = build_popularity_ranking(train_df)
        predictions = predict_popularity_ratings(test_df, train_df)
        rating_metrics = compute_rmse_mae(y_true, predictions)
        recommendations = recommend_popular_top_n(train_df, popularity, n=10)
        ranking_metrics = compute_ranking_metrics(test_df, recommendations, k=10)
        results.append({
            "Split": split,
            "Model": "popularity",
            "k": "-",
            "RMSE": rating_metrics["rmse"],
            "MAE": rating_metrics["mae"],
            "Recall@10": ranking_metrics["recall@10"],
            "nDCG@10": ranking_metrics["ndcg@10"],
        })

    return pd.DataFrame(results)


if __name__ == "__main__":
    results = evaluate_models()
    print(results.to_string(index=False))
    print("\nMean over the five splits:")
    print(results.groupby(["Model", "k"])[["RMSE", "MAE", "Recall@10", "nDCG@10"]]
          .mean().round(4).to_string())