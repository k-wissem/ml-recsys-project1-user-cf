from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from scipy.sparse import csr_matrix

# MovieLens 100K has fixed counts: 943 users and 1,682 movies.
# Keeping these constants ensures every split builds a matrix of the exact same shape.
NUM_USERS = 943
NUM_ITEMS = 1682

# Official 80/20 splits provided by GroupLens; we use these instead of custom random splits.
OFFICIAL_SPLITS = ("u1", "u2", "u3", "u4", "u5")

# Relative paths checked automatically when no custom data_dir is passed.
# This avoids hardcoding personal machine paths like C:\Users\...
DEFAULT_DATA_CANDIDATES = (
    Path("../05_DATASETS/ml-100k"), 
    Path("../../ml-100k"),
    Path("ml-100k"),
    Path("05_DATASETS/ml-100k"),
    Path("PROJECT_01_User_Based_CF/05_DATASETS/ml-100k"),
)


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    """Resolve MovieLens 100K directory from an explicit path or known relative locations."""
    # If the caller explicitly provides a path, respect it directly.
    if data_dir is not None:
        return Path(data_dir)

    # Otherwise, check common relative locations where ml-100k may be placed.
    for candidate in DEFAULT_DATA_CANDIDATES:
        if candidate.exists():
            return candidate

    # Fallback path used in error messages if none of the candidate folders exist.
    return DEFAULT_DATA_CANDIDATES[0]


def load_split_dataframes(
    data_dir: str | Path | None = None, split: str = "u1"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load an official MovieLens 100K train/test split (u1..u5) as DataFrames."""
    # Reject unknown split names early so typos fail loudly and clearly.
    if split not in OFFICIAL_SPLITS:
        raise ValueError(f"Invalid split '{split}'. Expected one of {OFFICIAL_SPLITS}.")

    root = resolve_data_dir(data_dir)
    train_path = root / f"{split}.base"
    test_path = root / f"{split}.test"

    # Verify both train and test files exist before reading.
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Could not find '{train_path.name}' or '{test_path.name}' in '{root}'."
        )

    # MovieLens split files are tab-separated with no header row.
    columns = ["user_id", "item_id", "rating", "timestamp"]
    train_df = pd.read_csv(train_path, sep="\t", names=columns, engine="python")
    test_df = pd.read_csv(test_path, sep="\t", names=columns, engine="python")
    return train_df, test_df


def build_interaction_matrix(
    df: pd.DataFrame,
    num_users: int = NUM_USERS,
    num_items: int = NUM_ITEMS,
) -> csr_matrix:
    """Build a sparse user-item CSR matrix using 0-based user/item indices."""
    # MovieLens IDs start at 1, while Python/NumPy/SciPy matrix indices start at 0.
    user_idx = df["user_id"].to_numpy() - 1
    item_idx = df["item_id"].to_numpy() - 1
    ratings = df["rating"].to_numpy(dtype=float)

    # CSR (Compressed Sparse Row) makes row slicing (user ratings) fast and memory-light.
    return csr_matrix(
        (ratings, (user_idx, item_idx)),
        shape=(num_users, num_items),
        dtype=float,
    )


def load_split_sparse(
    data_dir: str | Path | None = None, split: str = "u1"
) -> Dict[str, object]:
    """Load a single official split and return train/test DataFrames and train CSR matrix."""
    train_df, test_df = load_split_dataframes(data_dir, split=split)
    train_matrix = build_interaction_matrix(train_df)
    return {
        "split": split,
        "train_df": train_df,
        "test_df": test_df,
        "train_matrix": train_matrix,
    }


def load_all_splits(
    data_dir: str | Path | None = None,
) -> Dict[str, Dict[str, object]]:
    """Load all five official MovieLens 100K splits (u1 through u5)."""
    # Load u1..u5 consistently so cross-split evaluation uses the exact same pipeline.
    return {split: load_split_sparse(data_dir, split=split) for split in OFFICIAL_SPLITS}