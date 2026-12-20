import pandas as pd

NUM_USERS = 943
COLD_START_THRESHOLD = 5


def identify_cold_start_users(train_df, threshold=COLD_START_THRESHOLD):
  
    rating_counts = train_df.groupby("user_id").size()

    rating_counts = rating_counts.reindex(
        range(1, NUM_USERS + 1),
        fill_value=0,
    )

    cold_start_users = rating_counts[
        rating_counts < threshold
    ]

    return cold_start_users


def analyze_cold_start(train_df, threshold=COLD_START_THRESHOLD):
    """
    Calculate the number and percentage of cold-start users.
    """
    cold_users = identify_cold_start_users(train_df, threshold=threshold)

    total_users = NUM_USERS
    cold_users_count = len(cold_users)
    percentage = (cold_users_count / total_users) * 100

    results = {
        "total_users": total_users,
        "cold_start_users": cold_users_count,
        "other_users": total_users - cold_users_count,
        "cold_start_percentage": percentage,
    }

    return results, cold_users


def analyze_all_splits(data_dir, threshold=COLD_START_THRESHOLD):
    """
    Analyze cold-start users in all five official splits.
    """
    from src.data.movielens_loader import load_split_sparse

    results = []

    for split in ["u1", "u2", "u3", "u4", "u5"]:
        split_data = load_split_sparse(
            data_dir=data_dir,
            split=split,
        )

        train_df = split_data["train_df"]

        analysis, cold_users = analyze_cold_start(train_df, threshold=threshold)

        results.append({
            "Split": split,
            "Total Users": analysis["total_users"],
            "Cold-Start Users": analysis["cold_start_users"],
            "Other Users": analysis["other_users"],
            "Percentage (%)": round(
                analysis["cold_start_percentage"], 3
            ),
        })

    return pd.DataFrame(results)