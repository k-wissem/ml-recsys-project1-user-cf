from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.data.movielens_loader import load_split_sparse, resolve_data_dir
from src.models.cosine_knn import compute_cosine_similarity, predict_rating, recommend_top_n
from src.models.pearson_similarity import compute_pearson_similarity
from src.evaluation.popularity_baseline import build_popularity_ranking, recommend_popular_items
from src.evaluation.metrics import evaluate_models
from src.evaluation.cold_start import analyze_cold_start
from src.evaluation.cold_start_performance import analyze_cold_start_performance

ACCENT = "#7C3AED"
ACCENT2 = "#2563EB"
PAGES = ["Dashboard", "Recommendations", "Similar Users", "User History", "Model Evaluation", "Cold Start Analysis"]

st.set_page_config(page_title="MovieRec | User-Based Recommendations", page_icon="🎬", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.block-container{padding-top:1.6rem;padding-bottom:3rem;max-width:1280px}
[data-testid="stMetric"]{background:linear-gradient(135deg,rgba(124,58,237,.10),rgba(37,99,235,.08));border:1px solid rgba(124,58,237,.25);padding:16px 18px;border-radius:16px}
[data-testid="stMetricLabel"]{font-weight:600}
.hero{background:linear-gradient(120deg,#312E81,#7C3AED 55%,#2563EB);color:white;padding:26px 30px;border-radius:20px;margin-bottom:22px}
.hero h1{margin:0 0 6px 0;font-size:2.15rem}.hero p{margin:0;opacity:.92}
.section-note{color:#6B7280;font-size:.92rem;margin-top:-6px}
div.stButton>button{border-radius:10px;font-weight:600}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading MovieLens data...")
def load_project_data(split: str):
    return load_split_sparse(split=split)

@st.cache_data(show_spinner=False)
def load_movie_titles(data_dir: str) -> pd.DataFrame:
    item_file = Path(data_dir) / "u.item"
    if not item_file.exists():
        raise FileNotFoundError(f"Could not find u.item in: {item_file}")
    movies = pd.read_csv(item_file, sep="|", header=None, encoding="latin-1", usecols=[0, 1], names=["item_id", "title"], engine="python")
    movies["item_id"] = movies["item_id"].astype(int)
    return movies

@st.cache_resource(show_spinner="Calculating user similarities...")
def get_similarity_matrix(_train_matrix, method: str, split: str):
    return compute_cosine_similarity(_train_matrix) if method == "Cosine" else compute_pearson_similarity(_train_matrix)

@st.cache_resource(show_spinner="Preparing recommendations...")
def get_cf_recommendations(_train_matrix, _similarity, method: str, n: int, k: int, split: str):
    return recommend_top_n(_train_matrix, _similarity, n=n, k=k)

@st.cache_data(show_spinner="Preparing popularity baseline...")
def get_popularity_ranking(train_df: pd.DataFrame):
    return build_popularity_ranking(train_df)

@st.cache_data(show_spinner="Evaluating all five official splits...")
def get_evaluation_results(data_dir: str):
    return evaluate_models(data_dir=data_dir, splits=("u1", "u2", "u3", "u4", "u5"), k_values=(10, 20, 40, 60))

@st.cache_data(show_spinner="Analyzing cold-start performance across five splits...")
def get_cold_start_performance(data_dir: str):
    return analyze_cold_start_performance(data_dir=data_dir)

def hero(title: str, subtitle: str):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def add_movie_titles(items: pd.DataFrame, movie_titles: pd.DataFrame) -> pd.DataFrame:
    return items.merge(movie_titles, on="item_id", how="left")

def get_user_history(train_df, user_id, movie_titles):
    history = train_df.loc[train_df["user_id"] == user_id, ["item_id", "rating"]].copy()
    return add_movie_titles(history, movie_titles).sort_values(["rating", "title"], ascending=[False, True])

def get_similar_users(similarity, user_id: int, top_n: int = 10):
    scores = similarity[user_id - 1]
    rows = []
    for other_idx in scores.argsort()[::-1]:
        score = float(scores[other_idx])
        if other_idx == user_id - 1 or score <= 0:
            continue
        rows.append({"Similar user ID": int(other_idx + 1), "Similarity": score})
        if len(rows) == top_n:
            break
    return pd.DataFrame(rows)

def bar_chart(df, x, y, color=ACCENT, horizontal=False):
    if horizontal:
        chart = alt.Chart(df).mark_bar(color=color, cornerRadiusEnd=5).encode(
            x=alt.X(f"{x}:Q", title=x), y=alt.Y(f"{y}:N", sort="-x", title=y),
            tooltip=[y, alt.Tooltip(x, format=".4f")])
    else:
        chart = alt.Chart(df).mark_bar(color=color, cornerRadiusEnd=5).encode(
            x=alt.X(f"{x}:N", sort=None, title=x), y=alt.Y(f"{y}:Q", title=y),
            tooltip=[x, alt.Tooltip(y, format=".4f")])
    return chart.properties(height=340)

st.sidebar.title("🎬 MovieRec")
st.sidebar.caption("User-Based Collaborative Filtering · MovieLens 100K")
page = st.sidebar.radio("Navigation", PAGES)
st.sidebar.divider()
split = st.sidebar.selectbox("MovieLens split", ["u1", "u2", "u3", "u4", "u5"], index=0,
                             help="Official split used by the interactive pages.")
try:
    data = load_project_data(split)
    train_df, test_df, train_matrix = data["train_df"], data["test_df"], data["train_matrix"]
    data_dir = str(resolve_data_dir())
    movie_titles = load_movie_titles(data_dir)
except Exception as exc:
    st.error(f"Could not load the project data: {exc}")
    st.info("Run the application from the 03_CODE directory and check that the MovieLens 100K folder is available at the location expected by movielens_loader.py.")
    st.stop()
st.sidebar.caption(f"Loaded split: **{split}**")
st.sidebar.caption(f"Training ratings: **{len(train_df):,}** · Test ratings: **{len(test_df):,}**")

if page == "Dashboard":
    hero("Movie Recommendation Dashboard", "Personalized recommendations from users with similar rating behaviour.")
    total_users, total_movies = 943, 1682
    sparsity = (1 - len(train_df) / (total_users * total_movies)) * 100
    cols = st.columns(4)
    cols[0].metric("Users", f"{total_users:,}")
    cols[1].metric("Movies", f"{total_movies:,}")
    cols[2].metric("Training ratings", f"{len(train_df):,}")
    cols[3].metric("Matrix sparsity", f"{sparsity:.2f}%")
    cols = st.columns(4)
    cols[0].metric("Test ratings", f"{len(test_df):,}")
    cols[1].metric("Mean training rating", f"{train_df['rating'].mean():.2f} / 5")
    cols[2].metric("Ratings per user", f"{len(train_df)/total_users:.1f}")
    cols[3].metric("Matrix density", f"{100-sparsity:.2f}%")
    st.subheader("Project overview")
    left, right = st.columns(2)
    with left:
        st.markdown("**Recommendation methods**\n\n- Cosine similarity\n- Pearson correlation\n- Popularity baseline")
    with right:
        st.markdown("**Application features**\n\n- Personalized Top-N recommendations\n- Similar-user exploration\n- User rating history\n- Model evaluation\n- Cold-start analysis")
    st.subheader("Training rating distribution")
    rating_counts = train_df["rating"].value_counts().sort_index().rename_axis("Rating").reset_index(name="Count")
    st.altair_chart(bar_chart(rating_counts, "Rating", "Count"), use_container_width=True)
    st.caption(f"Statistics correspond to official training split {split}.")

elif page == "Recommendations":
    hero("Movie Recommendations", "Generate a personalized Top-N list for a selected MovieLens user.")
    c = st.columns(4)
    user_id = c[0].number_input("User ID", 1, 943, 1, step=1)
    method = c[1].selectbox("Recommendation method", ["Cosine", "Pearson", "Popularity"])
    top_n = c[2].selectbox("Number of movies", [5, 10, 15, 20], index=1)
    k = c[3].selectbox("Number of neighbors (K)", [10, 20, 30, 40, 60], index=1, disabled=(method == "Popularity"))
    if st.button("Generate recommendations", type="primary"):
        with st.spinner("Finding movies for this user..."):
            if method == "Popularity":
                recs = recommend_popular_items(int(user_id), train_df, get_popularity_ranking(train_df), top_n=top_n)
                recs = add_movie_titles(recs[["item_id", "rating_count", "average_rating"]].copy(), movie_titles)
                recs.insert(0, "Rank", range(1, len(recs) + 1))
                recs = recs.rename(columns={"title": "Movie title", "average_rating": "Average training rating", "rating_count": "Training ratings"})
                st.success(f"Found {len(recs)} popular recommendations for User {user_id}.")
                st.dataframe(recs[["Rank", "Movie title", "Average training rating", "Training ratings"]], use_container_width=True, hide_index=True,
                             column_config={"Rank": st.column_config.NumberColumn(width="small"),
                                            "Movie title": st.column_config.TextColumn(width="large"),
                                            "Average training rating": st.column_config.NumberColumn(format="%.2f", width="medium"),
                                            "Training ratings": st.column_config.NumberColumn(width="medium")})
                st.caption("Popularity rank is based on training rating count, then average rating. The displayed value is the average training rating, not a personalized predicted rating.")
            else:
                similarity = get_similarity_matrix(train_matrix, method, split)
                item_ids = get_cf_recommendations(train_matrix, similarity, method, int(top_n), int(k), split).get(int(user_id), [])
                predicted = [float(predict_rating(int(user_id) - 1, int(item_id) - 1, train_matrix, similarity, k=int(k))) for item_id in item_ids]
                recs = add_movie_titles(pd.DataFrame({"item_id": item_ids, "Predicted rating": predicted}), movie_titles)
                recs.insert(0, "Rank", range(1, len(recs) + 1))
                recs = recs.rename(columns={"title": "Movie title"})
                if recs.empty:
                    st.warning("No recommendations were produced for this user.")
                else:
                    st.success(f"Found {len(recs)} recommendations for User {user_id} using {method} similarity and K={k}.")
                    st.dataframe(recs[["Rank", "Movie title", "Predicted rating"]], use_container_width=True, hide_index=True,
                                 column_config={"Rank": st.column_config.NumberColumn(width="small"),
                                                "Movie title": st.column_config.TextColumn(width="large"),
                                                "Predicted rating": st.column_config.NumberColumn(format="%.2f", width="medium")})
                    st.caption("Rank is based on the recommendation score inside recommend_top_n(), which applies shrinkage according to how many neighbors rated each movie. Predicted rating is a separate estimate from predict_rating(), without that shrinkage, so predicted ratings are not guaranteed to decrease strictly with Rank.")

elif page == "Similar Users":
    hero("Similar Users", "Users whose rating patterns are closest to the selected user.")
    c = st.columns(3)
    user_id = c[0].number_input("User ID", 1, 943, 1, step=1)
    method = c[1].selectbox("Similarity method", ["Cosine", "Pearson"])
    top_n = c[2].selectbox("Number of similar users", [5, 10, 15, 20], index=1)
    if st.button("Find similar users", type="primary"):
        similar = get_similar_users(get_similarity_matrix(train_matrix, method, split), int(user_id), int(top_n))
        if similar.empty:
            st.warning("No users with positive similarity were found.")
        else:
            st.success(f"Most similar users to User {user_id} ({method})")
            left, right = st.columns([1, 1.4])
            with left:
                st.dataframe(similar, use_container_width=True, hide_index=True,
                             column_config={"Similar user ID": st.column_config.NumberColumn(width="medium"),
                                            "Similarity": st.column_config.NumberColumn(format="%.4f", width="medium")})
            with right:
                chart_df = similar.assign(**{"User": similar["Similar user ID"].astype(str)})
                st.altair_chart(bar_chart(chart_df, "Similarity", "User", ACCENT2, horizontal=True), use_container_width=True)

elif page == "User History":
    hero("User Rating History", "Movies and ratings recorded for a selected user in the training split.")
    user_id = st.number_input("User ID", 1, 943, 1, step=1)
    history = get_user_history(train_df, int(user_id), movie_titles)
    if history.empty:
        st.warning("No training ratings were found for this user in the selected split.")
    else:
        c = st.columns(4)
        c[0].metric("Movies rated", len(history))
        c[1].metric("Average rating", f"{history['rating'].mean():.2f} / 5")
        c[2].metric("Highest rating", f"{history['rating'].max():.0f} / 5")
        c[3].metric("Movies rated 4–5", int((history["rating"] >= 4).sum()))
        show_all = st.checkbox("Show all rated movies", value=False)
        shown = history if show_all else history.head(10)
        st.subheader(f"{'All rated movies' if show_all else 'Top rated movies'} ({len(shown)} of {len(history)})")
        st.dataframe(shown[["title", "rating"]].rename(columns={"title": "Movie title", "rating": "User rating"}),
                     use_container_width=True, hide_index=True,
                     column_config={"Movie title": st.column_config.TextColumn(width="large"),
                                    "User rating": st.column_config.NumberColumn(format="%.0f", width="small")})
        st.subheader("Rating distribution")
        distribution = history["rating"].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0).rename_axis("Rating").reset_index(name="Number of movies")
        st.altair_chart(bar_chart(distribution, "Rating", "Number of movies", ACCENT2), use_container_width=True)

elif page == "Model Evaluation":
    hero("Model Evaluation", "Five official MovieLens splits · K = 10, 20, 40, 60 · popularity baseline included.")
    st.info("RMSE and MAE: lower is better. Recall@10 and nDCG@10: higher is better. A test movie is relevant when its rating is at least 4.")
    if st.button("Run model evaluation", type="primary"):
        results = get_evaluation_results(data_dir)
        if results.empty:
            st.warning("No evaluation results were returned.")
        else:
            st.session_state["evaluation_results"] = results
    if "evaluation_results" in st.session_state:
        results = st.session_state["evaluation_results"].copy()
        means = results.groupby(["Model", "k"], as_index=False)[["RMSE", "MAE", "Recall@10", "nDCG@10"]].mean()
        def config_label(row):
            return f"{row['Model']} · K={row['k']}" if str(row["k"]).isdigit() else str(row["Model"])
        c = st.columns(4)
        for col, metric_name, ascending in zip(c, ["RMSE", "MAE", "Recall@10", "nDCG@10"], [True, True, False, False]):
            best = means.loc[means[metric_name].idxmin() if ascending else means[metric_name].idxmax()]
            col.metric(f"Best {metric_name}", f"{best[metric_name]:.4f}", config_label(best))
        st.subheader("Average results across the five splits")
        st.dataframe(means.round(4), use_container_width=True, hide_index=True)
        metric = st.selectbox("Metric to display", ["RMSE", "MAE", "Recall@10", "nDCG@10"])
        chart_df = means.copy()
        chart_df["Configuration"] = chart_df.apply(lambda r: f"{r['Model']} K={r['k']}" if str(r["k"]).isdigit() else str(r["Model"]), axis=1)
        st.altair_chart(bar_chart(chart_df, "Configuration", metric), use_container_width=True)
        st.subheader("Results by split")
        split_chart = results.pivot_table(index="Split", columns="Model", values=metric, aggfunc="mean")
        st.line_chart(split_chart)
        with st.expander("Complete evaluation results"):
            st.dataframe(results, use_container_width=True, hide_index=True)
        st.download_button("Download evaluation results (CSV)", results.to_csv(index=False).encode("utf-8"),
                           "model_evaluation_results.csv", "text/csv")
    else:
        st.caption("Select “Run model evaluation” to calculate and display the metrics.")

else:
    hero("Cold Start Analysis", "Formal cold-start users have fewer than 5 training ratings; performance is compared for low-history users below 30 ratings.")
    analysis, cold_users = analyze_cold_start(train_df, threshold=5)
    st.subheader(f"Cold-start users in split {split}")
    c = st.columns(3)
    c[0].metric("Total users", f"{analysis['total_users']:,}")
    c[1].metric("Cold-start users (<5)", f"{analysis['cold_start_users']:,}")
    c[2].metric("Cold-start percentage", f"{analysis['cold_start_percentage']:.2f}%")
    counts = pd.DataFrame({"Group": ["Cold-start users", "Other users"], "Users": [analysis["cold_start_users"], analysis["other_users"]]})
    if analysis["cold_start_users"] == 0:
        st.info(f"No formal cold-start users (<5 training ratings) were found in split {split}. This is expected in MovieLens 100K, where users have many ratings overall.")
    else:
        st.altair_chart(bar_chart(counts, "Group", "Users", ACCENT2), use_container_width=True)
    st.subheader("Formal cold-start users across all five splits")
    split_rows = []
    for split_name in ["u1", "u2", "u3", "u4", "u5"]:
        split_analysis, _ = analyze_cold_start(load_project_data(split_name)["train_df"], threshold=5)
        split_rows.append({"Split": split_name, "Cold-start users (<5)": split_analysis["cold_start_users"],
                           "Other users": split_analysis["other_users"], "Cold-start %": split_analysis["cold_start_percentage"]})
    split_counts = pd.DataFrame(split_rows)
    left, right = st.columns([1.2, 1])
    with left:
        st.altair_chart(bar_chart(split_counts, "Split", "Cold-start users (<5)", ACCENT), use_container_width=True)
    with right:
        st.dataframe(split_counts.round({"Cold-start %": 2}), use_container_width=True, hide_index=True)
    with st.expander("Cold-start user IDs and training rating counts"):
        cold_table = cold_users.rename("Training ratings").reset_index().rename(columns={"user_id": "User ID"})
        st.dataframe(cold_table, use_container_width=True, hide_index=True)
    st.divider()
    st.subheader("Low-history performance comparison")
    st.warning("Performance uses fewer than 30 training ratings, as defined in cold_start_performance.py, because fewer than 5 gives almost no users in MovieLens 100K.")
    if st.button("Run cold-start performance analysis", type="primary"):
        st.session_state["cold_start_performance"] = get_cold_start_performance(data_dir)
    if "cold_start_performance" in st.session_state:
        performance = st.session_state["cold_start_performance"].copy()
        summary_rows = []
        for label, prefix in [("Low-history (<30)", "Cold"), ("Other users (≥30)", "Other")]:
            summary_rows.append({"Group": label, "RMSE": performance[f"{prefix} RMSE"].mean(), "MAE": performance[f"{prefix} MAE"].mean(),
                                 "Recall@10": performance[f"{prefix} Recall@10"].mean(), "nDCG@10": performance[f"{prefix} nDCG@10"].mean()})
        summary = pd.DataFrame(summary_rows)
        st.subheader("Five-split averages")
        st.dataframe(summary.round(4), use_container_width=True, hide_index=True)
        metric = st.selectbox("Metric to compare", ["RMSE", "MAE", "Recall@10", "nDCG@10"])
        st.altair_chart(bar_chart(summary, "Group", metric), use_container_width=True)
        st.caption("Recall@10 must be interpreted carefully: low-history users have fewer relevant test movies, so their recall denominator is smaller.")
        with st.expander("Results by split"):
            st.dataframe(performance.round(4), use_container_width=True, hide_index=True)
        st.download_button("Download cold-start results (CSV)", performance.to_csv(index=False).encode("utf-8"),
                           "cold_start_performance.csv", "text/csv")
    else:
        st.caption("Select “Run cold-start performance analysis” to calculate the performance metrics for the five splits.")
