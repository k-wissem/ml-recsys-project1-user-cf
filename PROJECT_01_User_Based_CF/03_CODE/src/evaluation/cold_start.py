
import pandas as pd

NUM_USERS = 943
COLD_START_THRESHOLD = 5


def identify_cold_start_users(train_df):
    """
    Identify users who have fewer than 5 ratings in the training data.
    """
    rating_counts = train_df.groupby("user_id").size()

    rating_counts = rating_counts.reindex(
        range(1, NUM_USERS + 1),
        fill_value=0
    )

    cold_start_users = rating_counts[
        rating_counts < COLD_START_THRESHOLD
    ]

    return cold_start_users


def analyze_cold_start(train_df):
    """
    Calculate the number and percentage of cold-start users.
    """
    cold_users = identify_cold_start_users(train_df)

    total_users = NUM_USERS
    cold_users_count = len(cold_users)
    percentage = (cold_users_count / total_users) * 100

    results = {
        "total_users": total_users,
        "cold_start_users": cold_users_count,
        "other_users": total_users - cold_users_count,
        "cold_start_percentage": percentage
    }

    return results, cold_users
