from pathlib import Path

import pandas as pd
import streamlit as st

from src.data.movielens_loader import load_split_sparse, resolve_data_dir
from src.models.cosine_knn import compute_cosine_similarity, recommend_top_n
from src.models.pearson_similarity import compute_pearson_similarity
from src.evaluation.popularity_baseline import (
    build_popularity_ranking,
    recommend_popular_items,
)
from src.evaluation.metrics import evaluate_models
from src.evaluation.cold_start import analyze_cold_start
from src.evaluation.cold_start_performance import analyze_cold_start_performance


# ---------------------------------------------------------
# Page configuration and styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="MovieRec | User-Based Recommendations",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        [data-testid="stMetric"] {
            background: rgba(128, 128, 128, 0.08);
            border: 1px solid rgba(128, 128, 128, 0.18);
            padding: 14px 16px;
            border-radius: 12px;
        }
        .muted {
            color: #888888;
            font-size: 0.88rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Cached data loading and calculations
# ---------------------------------------------------------
@st.cache_resource(show_spinner="Loading MovieLens data...")
def load_project_data(split: str):
    return load_split_sparse(split=split)


@st.cache_data(show_spinner=False)
def load_movie_titles(data_dir: str) -> pd.DataFrame:
    item_file = Path(data_dir) / "u.item"

    if not item_file.exists():
        raise FileNotFoundError(f"Could not find u.item in: {item_file}")

    movies = pd.read_csv(
        item_file,
        sep="|",
        header=None,
        encoding="latin-1",
        usecols=[0, 1],
        names=["item_id", "title"],
        engine="python",
    )
    movies["item_id"] = movies["item_id"].astype(int)
    return movies


@st.cache_resource(show_spinner="Calculating user similarities...")
def get_similarity_matrix(_train_matrix, method: str, split: str):
    if method == "Cosine":
        return compute_cosine_similarity(_train_matrix)
    return compute_pearson_similarity(_train_matrix)


@st.cache_resource(show_spinner="Preparing recommendations...")
def get_cf_recommendations(
    _train_matrix, _similarity, method: str, n: int, k: int, split: str
):
    return recommend_top_n(_train_matrix, _similarity, n=n, k=k)


@st.cache_data(show_spinner="Preparing popularity baseline...")
def get_popularity_ranking(train_df: pd.DataFrame):
    return build_popularity_ranking(train_df)


@st.cache_data(show_spinner="Evaluating all five official splits...")
def get_evaluation_results(data_dir: str):
    return evaluate_models(
        data_dir=data_dir,
        splits=("u1", "u2", "u3", "u4", "u5"),
        k_values=(10, 20, 40, 60),
    )


@st.cache_data(show_spinner="Analyzing cold-start performance across five splits...")
def get_cold_start_performance(data_dir: str):
    return analyze_cold_start_performance(data_dir=data_dir)


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------
def add_movie_titles(items: pd.DataFrame, movie_titles: pd.DataFrame) -> pd.DataFrame:
    return items.merge(movie_titles, on="item_id", how="left")


def get_user_history(train_df: pd.DataFrame, user_id: int, movie_titles: pd.DataFrame):
    history = train_df.loc[
        train_df["user_id"] == user_id, ["item_id", "rating"]
    ].copy()
    history = add_movie_titles(history, movie_titles)
    return history.sort_values(["rating", "title"], ascending=[False, True])


def get_similar_users(similarity, user_id: int, top_n: int = 10):
    user_scores = similarity[user_id - 1]
    similar_ids = user_scores.argsort()[::-1]
    rows = []

    for other_idx in similar_ids:
        score = float(user_scores[other_idx])
        if other_idx == user_id - 1 or score <= 0:
            continue

        rows.append({
            "Similar user ID": int(other_idx + 1),
            "Similarity": score,
        })

        if len(rows) == top_n:
            break

    return pd.DataFrame(rows)


# ---------------------------------------------------------
# Sidebar and data loading
# ---------------------------------------------------------
st.sidebar.title("🎬 MovieRec")
st.sidebar.caption("User-Based Collaborative Filtering")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Recommendations",
        "Similar Users",
        "User History",
        "Model Evaluation",
        "Cold Start Analysis",
    ],
)

st.sidebar.divider()
split = st.sidebar.selectbox(
    "MovieLens split",
    ["u1", "u2", "u3", "u4", "u5"],
    index=0,
    help="Select the official split used by the interactive pages.",
)

try:
    data = load_project_data(split)
    train_df = data["train_df"]
    test_df = data["test_df"]
    train_matrix = data["train_matrix"]
    data_dir = str(resolve_data_dir())
    movie_titles = load_movie_titles(data_dir)
except Exception as exc:
    st.error(f"Could not load the project data: {exc}")
    st.info(
        "Run the application from the 03_CODE directory and check that "
        "the MovieLens 100K folder is available at the location expected "
        "by movielens_loader.py."
    )
    st.stop()

st.sidebar.caption(f"Loaded split: **{split}**")
st.sidebar.caption(f"Training ratings: **{len(train_df):,}**")


# ---------------------------------------------------------
# Dashboard
# ---------------------------------------------------------
if page == "Dashboard":
    st.title("Movie Recommendation Dashboard")
    st.write(
        "Explore personalized movie recommendations generated with "
        "user-based collaborative filtering."
    )

    total_users = 943
    total_movies = 1682
    sparsity = (1 - len(train_df) / (total_users * total_movies)) * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Users", f"{total_users:,}")
    c2.metric("Movies", f"{total_movies:,}")
    c3.metric("Training ratings", f"{len(train_df):,}")
    c4.metric("Matrix sparsity", f"{sparsity:.2f}%")

    st.subheader("Project overview")
    left, right = st.columns(2)
    with left:
        st.markdown(
            """
            **Recommendation methods**
            - Cosine similarity
            - Pearson correlation
            - Popularity baseline
            """
        )
    with right:
        st.markdown(
            """
            **Application features**
            - Personalized top-N recommendations
            - Similar-user exploration
            - User rating history
            - Model evaluation
            - Cold-start analysis
            """
        )

    st.subheader("Training rating distribution")
    rating_counts = (
        train_df["rating"].value_counts()
        .sort_index()
        .rename_axis("Rating")
        .reset_index(name="Count")
    )
    st.bar_chart(rating_counts.set_index("Rating"))

    st.caption(
        "The statistics and chart above correspond to the selected training split."
    )


# ---------------------------------------------------------
# Recommendations
# ---------------------------------------------------------
elif page == "Recommendations":
    st.title("Movie Recommendations")
    st.write("Generate a personalized list of movies for a selected MovieLens user.")

    controls = st.columns(4)
    with controls[0]:
        user_id = st.number_input(
            "User ID", min_value=1, max_value=943, value=1, step=1
        )
    with controls[1]:
        method = st.selectbox(
            "Recommendation method", ["Cosine", "Pearson", "Popularity"]
        )
    with controls[2]:
        top_n = st.selectbox("Number of movies", [5, 10, 15, 20], index=1)
    with controls[3]:
        k = st.selectbox(
            "Number of neighbors (K)",
            [10, 20, 30, 40, 60],
            index=1,
            disabled=(method == "Popularity"),
        )

    if st.button("Generate recommendations", type="primary"):
        with st.spinner("Finding movies for this user..."):
            if method == "Popularity":
                popularity = get_popularity_ranking(train_df)
                recs = recommend_popular_items(
                    int(user_id), train_df, popularity, top_n=top_n
                )
                recs = recs[["item_id", "rating_count", "average_rating"]].copy()
                recs = add_movie_titles(recs, movie_titles)
                recs = recs.rename(
                    columns={
                        "rating_count": "Training rating count",
                        "average_rating": "Average training rating",
                    }
                )
                recs.insert(0, "Rank", range(1, len(recs) + 1))
                st.success(f"Found {len(recs)} popular recommendations for User {user_id}.")
                st.dataframe(
                    recs[["Rank", "title", "Training rating count", "Average training rating"]],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                similarity = get_similarity_matrix(train_matrix, method, split)
                recommendations = get_cf_recommendations(
                    train_matrix, similarity, method, int(top_n), int(k), split
                )
                item_ids = recommendations.get(int(user_id), [])
                recs = add_movie_titles(
                    pd.DataFrame({"item_id": item_ids}), movie_titles
                )
                recs.insert(0, "Rank", range(1, len(recs) + 1))

                st.success(
                    f"Found {len(recs)} recommendations for User {user_id} "
                    f"using {method} similarity and K={k}."
                )
                if recs.empty:
                    st.warning("No recommendations were produced for this user.")
                else:
                    st.dataframe(
                        recs[["Rank", "title"]],
                        use_container_width=True,
                        hide_index=True,
                    )
                    st.caption(
                        "The current recommend_top_n() function returns ranked movie IDs, "
                        "not predicted rating scores, so predicted ratings are not displayed."
                    )


# ---------------------------------------------------------
# Similar users
# ---------------------------------------------------------
elif page == "Similar Users":
    st.title("Similar Users")
    st.write("Find users whose rating patterns are most similar to the selected user.")

    c1, c2, c3 = st.columns(3)
    with c1:
        user_id = st.number_input("User ID", 1, 943, 1, step=1)
    with c2:
        method = st.selectbox("Similarity method", ["Cosine", "Pearson"])
    with c3:
        top_n = st.selectbox("Number of similar users", [5, 10, 15, 20], index=1)

    if st.button("Find similar users", type="primary"):
        similarity = get_similarity_matrix(train_matrix, method, split)
        similar = get_similar_users(similarity, int(user_id), top_n=int(top_n))

        if similar.empty:
            st.warning("No users with positive similarity were found.")
        else:
            st.success(f"Most similar users to User {user_id}")
            st.dataframe(
                similar.style.format({"Similarity": "{:.4f}"}),
                use_container_width=True,
                hide_index=True,
            )
            st.bar_chart(similar.set_index("Similar user ID")["Similarity"])


# ---------------------------------------------------------
# User history
# ---------------------------------------------------------
elif page == "User History":
    st.title("User Rating History")
    st.write("Explore the movies and ratings recorded for a selected user.")

    user_id = st.number_input("User ID", 1, 943, 1, step=1)
    history = get_user_history(train_df, int(user_id), movie_titles)

    if history.empty:
        st.warning("No training ratings were found for this user in the selected split.")
    else:
        h1, h2, h3 = st.columns(3)
        h1.metric("Movies rated", len(history))
        h2.metric("Average rating", f"{history['rating'].mean():.2f} / 5")
        h3.metric("Highest rating", f"{history['rating'].max():.0f} / 5")

        st.subheader("Rated movies")
        st.dataframe(
            history[["title", "rating"]].rename(
                columns={"title": "Movie", "rating": "User rating"}
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Rating distribution")
        distribution = (
            history["rating"].value_counts()
            .sort_index()
            .rename_axis("Rating")
            .reset_index(name="Number of movies")
        )
        st.bar_chart(distribution.set_index("Rating"))


# ---------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------
elif page == "Model Evaluation":
    st.title("Model Evaluation")
    st.write(
        "Compare the recommendation methods using the five official MovieLens "
        "100K train/test splits."
    )

    st.info(
        "The evaluation uses the existing evaluate_models() function. "
        "Results are calculated for K = 10, 20, 40 and 60 for the collaborative "
        "filtering models. The popularity baseline does not use K."
    )

    if st.button("Run model evaluation", type="primary"):
        results = get_evaluation_results(data_dir)

        if results.empty:
            st.warning("No evaluation results were returned.")
        else:
            st.session_state["evaluation_results"] = results

    if "evaluation_results" in st.session_state:
        results = st.session_state["evaluation_results"].copy()

        st.subheader("Average results across the five splits")
        numeric_columns = ["RMSE", "MAE", "Recall@10", "nDCG@10"]
        mean_results = (
            results.groupby(["Model", "k"], as_index=False)[numeric_columns]
            .mean()
            .round(4)
        )
        st.dataframe(mean_results, use_container_width=True, hide_index=True)

        st.subheader("Compare models")
        metric = st.selectbox(
            "Metric to display",
            ["RMSE", "MAE", "Recall@10", "nDCG@10"],
        )

        chart_data = (
            results.groupby("Model")[metric]
            .mean()
            .sort_values(ascending=(metric in ["RMSE", "MAE"]))
        )
        st.bar_chart(chart_data)

        st.subheader("Results by split")
        selected_metric = st.selectbox(
            "Detailed metric",
            numeric_columns,
            key="evaluation_detail_metric",
        )
        split_chart = results.pivot_table(
            index="Split",
            columns="Model",
            values=selected_metric,
            aggfunc="mean",
        )
        st.line_chart(split_chart)

        st.subheader("Complete evaluation results")
        st.dataframe(results, use_container_width=True, hide_index=True)

        st.download_button(
            "Download evaluation results (CSV)",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="model_evaluation_results.csv",
            mime="text/csv",
        )
    else:
        st.caption("Select “Run model evaluation” to calculate and display the metrics.")


# ---------------------------------------------------------
# Cold-start analysis
# ---------------------------------------------------------
elif page == "Cold Start Analysis":
    st.title("Cold Start Analysis")
    st.write(
        "Explore users with limited training history and compare their "
        "recommendation performance with other users."
    )

    threshold = 5
    analysis, cold_users = analyze_cold_start(train_df, threshold=threshold)

    st.subheader(f"Cold-start users in split {split}")
    st.caption(
        f"Definition used in the project: a cold-start user has fewer than "
        f"{threshold} ratings in the training data."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Total users", f"{analysis['total_users']:,}")
    c2.metric("Cold-start users", f"{analysis['cold_start_users']:,}")
    c3.metric("Cold-start percentage", f"{analysis['cold_start_percentage']:.2f}%")

    counts = pd.DataFrame(
        {
            "Group": ["Cold-start users", "Other users"],
            "Users": [analysis["cold_start_users"], analysis["other_users"]],
        }
    )
    st.bar_chart(counts.set_index("Group"))

    with st.expander("View cold-start user IDs and their training rating counts"):
        cold_table = cold_users.rename("Training ratings").reset_index()
        cold_table = cold_table.rename(columns={"user_id": "User ID"})
        st.dataframe(cold_table, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Performance comparison")

    st.warning(
        "The performance experiment uses a threshold of fewer than 30 ratings, "
        "as defined in cold_start_performance.py. This is different from the "
        "formal cold-start definition of fewer than 5 ratings shown above."
    )

    if st.button("Run cold-start performance analysis", type="primary"):
        performance = get_cold_start_performance(data_dir)
        st.session_state["cold_start_performance"] = performance

    if "cold_start_performance" in st.session_state:
        performance = st.session_state["cold_start_performance"].copy()

        st.subheader("Results across the five splits")
        st.dataframe(
            performance.round(4),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Compare cold-start and other users")
        metric_options = [
            "Cold RMSE",
            "Other RMSE",
            "Cold MAE",
            "Other MAE",
            "Cold Recall@10",
            "Other Recall@10",
            "Cold nDCG@10",
            "Other nDCG@10",
        ]
        chosen_metrics = st.multiselect(
            "Metrics to display",
            metric_options,
            default=["Cold RMSE", "Other RMSE"],
        )

        if chosen_metrics:
            chart_data = performance.set_index("Split")[chosen_metrics]
            st.line_chart(chart_data)

        st.download_button(
            "Download cold-start results (CSV)",
            data=performance.to_csv(index=False).encode("utf-8"),
            file_name="cold_start_performance.csv",
            mime="text/csv",
        )
    else:
        st.caption(
            "Select “Run cold-start performance analysis” to calculate the "
            "performance metrics for the five splits."
        )
