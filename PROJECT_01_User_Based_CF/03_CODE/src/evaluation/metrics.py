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

##def compute_ranking_metrics calculates nDCG@10 and Recall@10