from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


def load_project(root):
    with ZipFile(Path(root) / "Data mining.zip") as archive:
        def csv(name):
            return pd.read_csv(archive.open("Data mining/" + name + ".csv"))

        movies = csv("artifacts/movies_clean").sort_values("movieId", ignore_index=True)
        genres = csv("artifacts/item_genres").set_index("Unnamed: 0")
        genres = genres.reindex(movies.movieId)
        assert genres.notna().all().all()
        raw_movies = csv("movies").sort_values("movieId")
        title_to_id = raw_movies.drop_duplicates("title").set_index("title").movieId
        canonical_ids = raw_movies.title.map(title_to_id)
        tags = csv("tags")
        tags["movieId"] = tags.movieId.map(dict(zip(raw_movies.movieId, canonical_ids)))
        tags["tag"] = tags.tag.str.strip().str.lower()
        tags = tags.dropna(subset=["movieId", "tag"])
        tags = tags[tags.tag.ne("")]
        tags = tags.sort_values("timestamp").drop_duplicates(["userId", "movieId", "tag"])
        train = csv("artifacts/train_df")
        test = csv("artifacts/test_df")
        saved_ratings = sparse.load_npz(BytesIO(archive.read("Data mining/artifacts/R_train.npz")))
        np.testing.assert_array_equal(saved_ratings.shape, (train.userId.nunique(), len(movies)))
        assert saved_ratings.nnz == len(train)
    return movies, genres.to_numpy(dtype=np.float32), tags, train, test


def build_training_state(ratings, movies, genres, tags):
    users = pd.Index(sorted(ratings.userId.unique()))
    items = pd.Index(movies.movieId)
    u = users.get_indexer(ratings.userId)
    i = items.get_indexer(ratings.movieId)
    assert (i >= 0).all() and not ratings.duplicated(["userId", "movieId"]).any()
    values = ratings.rating.to_numpy(dtype=np.float32)
    shape = (len(users), len(items))
    observed = sparse.csr_matrix((np.ones(len(values), dtype=np.float32), (u, i)), shape=shape)
    rating_matrix = sparse.csr_matrix((values, (u, i)), shape=shape)
    global_mean = float(values.mean(dtype=np.float64))
    user_means = ratings.groupby("userId").rating.mean().reindex(users).to_numpy(dtype=np.float32)
    item_means = ratings.groupby("movieId").rating.mean().reindex(items).fillna(global_mean).to_numpy()
    centered = sparse.csr_matrix((values - user_means[u], (u, i)), shape=shape)
    popularity = np.asarray(observed.sum(axis=0)).ravel()

    # Availability is relative to the tag author's fitting history for each fold.
    cutoff = ratings.groupby("userId").timestamp.max().rename("cutoff")
    available = tags.join(cutoff, on="userId").query("timestamp <= cutoff")
    tag_text = available.groupby("movieId").tag.agg(" ".join).reindex(items).fillna("")
    genre_text = movies.genres.replace("(no genres listed)", "").str.replace("|", " ", regex=False)
    text = genre_text.str.cat(tag_text.reset_index(drop=True), sep=" ")
    tfidf = TfidfVectorizer(min_df=2, max_features=1000, ngram_range=(1, 2), dtype=np.float32)
    return {
        "users": users, "items": items, "observed": observed, "ratings": rating_matrix,
        "centered": centered, "user_mean": user_means, "item_mean": item_means,
        "global_mean": global_mean, "popularity": popularity,
        "genres": normalize(genres), "tfidf": tfidf.fit_transform(text),
    }


def neighborhood_predictions(graph, observed, centered, from_items=False):
    if from_items:
        return (graph @ centered.T).T.toarray(), (graph @ observed.T).T.toarray()
    return (graph @ centered).toarray(), (graph @ observed).toarray()


def nearest_graph(matrix, k, block_size=128):
    # Blocked cosine avoids allocating a dense movie-by-movie matrix.
    unit = normalize(matrix)
    unit_by_column = unit.T.tocsc()
    columns = []
    weights = []
    for start in range(0, unit.shape[0], block_size):
        block = (unit[start:start + block_size] @ unit_by_column).toarray()
        rows = np.arange(len(block))
        block[rows, start + rows] = 0
        neighbors = np.argsort(-block, axis=1, kind="stable")[:, :k]
        columns.append(neighbors)
        weights.append(np.maximum(np.take_along_axis(block, neighbors, axis=1), 0))
    return np.vstack(columns), np.vstack(weights)


def graph_for_k(neighbors, weights, k):
    n_rows = len(neighbors)
    graph = sparse.csr_matrix(
        (weights[:, :k].ravel(), neighbors[:, :k].ravel(), np.arange(n_rows + 1) * k),
        shape=(n_rows, n_rows),
    )
    graph.eliminate_zeros()
    return graph


def cf_outputs(state, neighbors, weights, k, damp, from_items):
    graph = graph_for_k(neighbors, weights, k)
    numerator, support = neighborhood_predictions(graph, state["observed"], state["centered"], from_items)
    available = support > 0
    scores = np.full_like(numerator, -np.inf)
    np.divide(numerator, support + damp, out=scores, where=available)
    return scores, available


def predictions_for(scores, fallback):
    usable = np.where(np.isfinite(scores), scores, 0)
    return np.clip(fallback + usable, 0.5, 5.0)


def content_scores(state, feature_key):
    history = state["ratings"].copy()
    history.data = np.where(history.data >= 3.5, history.data - 2.5, 0)
    history.eliminate_zeros()
    empty = np.flatnonzero(np.diff(history.indptr) == 0)
    if len(empty):
        fallback = sparse.diags(np.isin(np.arange(history.shape[0]), empty).astype(np.float32))
        history = history + fallback @ state["observed"]
    features = state[feature_key]
    profiles = normalize(history @ features)
    result = profiles @ features.T
    return result.toarray() if sparse.issparse(result) else result


def top_items(score, popularity, excluded, k=10):
    score = np.nan_to_num(score, nan=-np.inf, neginf=-np.inf)
    candidates = np.ones(len(score), dtype=bool)
    candidates[excluded] = False
    pool = np.flatnonzero(candidates)
    ordered = np.lexsort((pool, -popularity[pool], -score[pool]))
    return pool[ordered[:k]]


def ranking_metrics(state, scores, held_out, k=10):
    relevant = held_out.loc[held_out.rating.ge(4)].groupby("userId").movieId
    discounts = 1 / np.log2(np.arange(2, k + 2))
    records, exposed = [], set()
    for uid, mids in relevant:
        u = state["users"].get_loc(uid)
        targets = state["items"].get_indexer(mids)
        user_scores = scores[u] if scores.ndim == 2 else scores
        top = top_items(user_scores, state["popularity"], state["observed"][u].indices, k)
        hit = np.isin(top, targets)
        exposed.update(top)
        genres = state["genres"][top]
        comparable = genres[np.linalg.norm(genres, axis=1) > 0]
        similarities = comparable @ comparable.T
        pairs = similarities[np.triu_indices(len(comparable), k=1)]
        records.append({
            "userId": uid, "precision": hit.sum() / k, "recall": hit.sum() / len(targets),
            "ndcg": (hit @ discounts[:len(hit)]) / discounts[:min(len(targets), k)].sum(),
            "genre_distance": float((1 - pairs).mean()) if len(pairs) else np.nan,
        })
    detail = pd.DataFrame(records)
    summary = detail.drop(columns="userId").mean().to_dict()
    return {**summary, "coverage_pct": 100 * len(exposed) / len(state["items"]), "users": len(detail)}, detail


def rating_errors(held_out, predicted):
    error = held_out.rating.to_numpy() - predicted
    return {"rmse": float(np.sqrt(np.mean(error ** 2))), "mae": float(np.mean(np.abs(error)))}


def held_out_indices(state, held_out):
    u = state["users"].get_indexer(held_out.userId)
    i = state["items"].get_indexer(held_out.movieId)
    assert (u >= 0).all() and (i >= 0).all()
    assert state["observed"][u, i].sum() == 0
    return u, i


def hybrid_scores(user_score, item_score, alpha):
    blended = np.where(np.isfinite(user_score), user_score, 0) * (1 - alpha)
    blended += np.where(np.isfinite(item_score), item_score, 0) * alpha
    blended[~(np.isfinite(user_score) | np.isfinite(item_score))] = -np.inf
    return blended


import os

import streamlit as st


st.set_page_config(page_title="MovieLens Recommender", page_icon="🎬", layout="wide")
root = Path(os.environ.get("MOVIELENS_PROJECT_ROOT", Path(__file__).resolve().parent))


@st.cache_resource
def app_data(project):
    movies, genres, tags, ratings, _ = load_project(project)
    state = build_training_state(ratings, movies, genres, tags)
    clusters = pd.read_csv(project / "user_clusters.csv")
    with ZipFile(project / "Phase5_Deliverables.zip") as su:
        with su.open("results/cf_results_summary.csv") as f:
            settings = pd.read_csv(f)
        with su.open("results/phase5_ranking_benchmark.csv") as f:
            ranking = pd.read_csv(f)
    return movies, state, clusters, settings, ranking


@st.cache_resource(show_spinner="Preparing collaborative neighborhoods…")
def app_cf_graph(project, model, k):
    _, state, _, _, _ = app_data(project)
    vectors = state["centered"].T if model == "Item CF" else state["centered"]
    near, weights = nearest_graph(vectors, k)
    return graph_for_k(near, weights, k)


def known_user_cf(user, model, k, damping):
    graph = app_cf_graph(root, model, k)
    if model == "Item CF":
        numerator, support = neighborhood_predictions(
            graph, state["observed"][user], state["centered"][user], True
        )
    else:
        numerator, support = neighborhood_predictions(
            graph[user], state["observed"], state["centered"]
        )
    numerator, support = numerator.ravel(), support.ravel()
    return np.divide(
        numerator, support + damping,
        out=np.full_like(numerator, -np.inf), where=support > 0,
    )


def seed_scores(picks, weights, features):
    selected = features[picks]
    if sparse.issparse(selected):
        profile = normalize(sparse.csr_matrix(weights.reshape(1, -1)) @ selected)
        return (profile @ features.T).toarray().ravel()
    profile = normalize((weights @ selected).reshape(1, -1))
    return (profile @ features.T).ravel()


def show_list(scores, excluded, size, explanation, score_label):
    indices = top_items(scores, state["popularity"], excluded, size)
    if not len(indices):
        st.info("No eligible titles are available for this selection.")
        return
    results = movies.iloc[indices][["title", "genres"]].copy()
    results.columns = ["Movie", "Genres"]
    results.insert(0, "Rank", np.arange(1, len(results) + 1))
    results["Genres"] = results["Genres"].str.replace("|", " · ", regex=False)
    values = scores[indices]
    results[score_label] = np.where(np.isfinite(values), values, np.nan)
    st.caption(explanation)
    st.dataframe(
        results, hide_index=True, width="stretch",
        column_config={score_label: st.column_config.NumberColumn(format="%.3f")},
    )
    counts = (results.Genres.str.split(" · ").explode()
              .loc[lambda values: values.ne("(no genres listed)")].value_counts().head(10))
    if not counts.empty:
        st.bar_chart(counts.rename("Movies in list"), horizontal=True, color="#297D79")


st.title("MovieLens Recommender")
st.caption("AIE323 Data Mining · Movie Recommendation & Audience Mining")
try:
    movies, state, clusters, settings, ranking = app_data(root)
except (OSError, KeyError, ValueError) as exc:
    st.error("The project data could not be loaded. Check that the original data and results archives are next to the app.")
    st.stop()

title_labels = dict(enumerate(
    movies.title + " · " + movies.movieId.astype(str)
))
catalog = sorted(title_labels, key=lambda index: title_labels[index].casefold())
discovery, audiences, evaluation = st.tabs(["Recommendations", "Audience segments", "Model evaluation"])
with discovery:
    mode = st.radio("Recommendation mode", ["Similar to a movie", "Use my ratings", "MovieLens user history"], horizontal=True)
    size = st.slider("Number of recommendations", min_value=5, max_value=20, value=10)
    if mode == "MovieLens user history":
        st.caption("Explore a public, anonymized MovieLens sample user's training history.")
        selected = st.selectbox("MovieLens user ID", state["users"].tolist())
        model = st.selectbox("Model", ["Hybrid CF", "User CF", "Item CF", "Genre profile", "Genre + tag TF-IDF", "Popularity"])
        if st.button("Get recommendations", key="known", type="primary"):
            user = state["users"].get_loc(selected)
            excluded = state["observed"][user].indices
            setting = settings.set_index("model")
            if model in {"User CF", "Item CF", "Hybrid CF"}:
                def scores_for(name):
                    return known_user_cf(user, name, int(setting.loc[name, "k"]), float(setting.loc[name, "damping"]))
                if model == "Hybrid CF":
                    scores = hybrid_scores(scores_for("User CF"), scores_for("Item CF"), float(setting.loc[model, "item_weight"]))
                else:
                    scores = scores_for(model)
                label = "Rating adjustment"
                explanation = "Collaborative scores are estimated adjustments from this user's mean rating. Blank scores indicate popularity fallback for candidates with no usable neighbors."
            elif model == "Popularity":
                scores = state["popularity"]
                label = "Training ratings"
                explanation = "Candidates are ranked by the number of ratings in the training set."
            else:
                feature_key = "genres" if model == "Genre profile" else "tfidf"
                rated = state["ratings"][user]
                positive = rated.data >= 3.5
                if positive.any():
                    scores = seed_scores(rated.indices[positive], rated.data[positive] - 2.5, state[feature_key])
                else:
                    scores = seed_scores(rated.indices, np.ones(len(rated.indices)), state[feature_key])
                label = "Content similarity"
                explanation = "Cosine similarity compares each movie's content with the user's training preference profile."
            show_list(scores, excluded, size, explanation, label)
    else:
        model = st.selectbox("Content features", ["Genres and MovieLens tags", "Genres"])
        feature_key = "tfidf" if model.startswith("Genres and") else "genres"
        if mode == "Similar to a movie":
            seed = st.selectbox("Search for a movie", catalog, index=None, format_func=title_labels.get)
            if st.button("Find similar movies", type="primary"):
                if seed is None:
                    st.warning("Select a movie to start.")
                else:
                    scores = seed_scores([seed], np.ones(1), state[feature_key])
                    show_list(scores, [seed], size, "Higher values indicate more similar metadata. Ties use the number of training ratings.", "Content similarity")
        else:
            picks = st.multiselect("Choose up to five movies you have seen", catalog, max_selections=5, format_func=title_labels.get)
            with st.form("preferences"):
                st.caption("Movies rated 3.5 stars or higher shape your profile. All selected titles are excluded from the result.")
                ratings = np.array([
                    st.select_slider(f"Rating for {movies.iloc[pick].title}", options=[v / 2 for v in range(1, 11)],
                                     value=4.0, key=f"stars_{pick}")
                    for pick in picks
                ])
                submitted = st.form_submit_button("Get recommendations", type="primary")
            if submitted:
                positive = ratings >= 3.5
                if not picks:
                    st.warning("Choose at least one movie and give it a rating.")
                elif positive.any():
                    scores = seed_scores(np.asarray(picks)[positive], ratings[positive] - 2.5, state[feature_key])
                    show_list(scores, picks, size, "Content similarity uses the metadata of movies you rated at least 3.5 stars.", "Content similarity")
                else:
                    show_list(state["popularity"], picks, size, "Your ratings supplied no positive examples. These are the most-rated unseen movies in the training data.", "Training ratings")
with audiences:
    st.subheader("Preference and activity groups")
    st.caption("Exploratory K-means on 610 training profiles. The silhouette score of 0.079 indicates weak separation.")
    counts = clusters.cluster_name.value_counts().rename("Users")
    st.bar_chart(counts, horizontal=True, color="#297D79")
    segment = st.selectbox("Explore a segment", counts.index.tolist())
    profile = clusters[clusters.cluster_name.eq(segment)]
    metrics = st.columns(3)
    metrics[0].metric("Users", len(profile))
    metrics[1].metric("Average rating", f"{profile.user_mean_rating.mean():.2f} / 5")
    metrics[2].metric("Average release year", f"{profile.avg_release_year.mean():.0f}")
    preferences = profile.filter(regex="^pref_").mean()
    preferences.index = preferences.index.str.removeprefix("pref_").str.replace("_", " ").str.title()
    st.bar_chart(preferences.sort_values().rename("Average deviation from users' usual ratings"), horizontal=True, color="#297D79")
with evaluation:
    st.subheader("Held-out top-10 ranking")
    st.caption("591 MovieLens users with a held-out rating of at least four stars. NDCG gives greater weight to relevant titles nearer the top of a list.")
    metric = st.selectbox("Display metric", ["ndcg", "precision", "recall", "coverage_pct", "genre_distance"],
                          format_func={"ndcg": "NDCG@10", "precision": "Precision@10", "recall": "Recall@10",
                                       "coverage_pct": "Catalog coverage (%)", "genre_distance": "Within-list genre distance"}.get)
    st.bar_chart(ranking.set_index("model")[metric], horizontal=True, color="#297D79")
    st.dataframe(ranking.round(4), hide_index=True, width="stretch")
st.caption("Data: GroupLens MovieLens ml-latest-small (Harper and Konstan, 2015).")
