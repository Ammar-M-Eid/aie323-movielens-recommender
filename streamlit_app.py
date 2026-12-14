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
import re

import streamlit as st


root = Path(os.environ.get("MOVIELENS_PROJECT_ROOT", Path(__file__).resolve().parent))

MODEL_NAMES = {
    "Hybrid CF": "Similar viewers + related movies",
    "User CF": "Similar viewers",
    "Item CF": "Related movies from rating history",
    "Genre profile": "Genres",
    "Genre + tag TF-IDF": "Genres and tags",
    "Popularity": "Most rated movies",
}
METRICS = {
    "ndcg": ("Top-of-list quality (NDCG@10)", "Rewards a relevant movie more when it appears near the top of the list."),
    "precision": ("Relevant share (Precision@10)", "Share of the 10 recommendations that received at least four stars in the user's held-out ratings."),
    "recall": ("Relevant movies found (Recall@10)", "Share of the user's highly rated held-out movies found in the top 10."),
    "coverage_pct": ("Catalog coverage (%)", "Share of all catalog movies shown at least once across the evaluated users' lists."),
    "genre_distance": ("Genre variety", "Average genre difference between pairs of movies within a list. Higher values indicate more varied lists."),
}


@st.cache_resource
def app_data(project):
    movies, genres, tags, ratings, _ = load_project(project)
    state = build_training_state(ratings, movies, genres, tags)
    clusters = pd.read_csv(project / "user_clusters.csv")
    with ZipFile(project / "Phase5_Deliverables.zip") as archive:
        with archive.open("results/cf_results_summary.csv") as source:
            settings = pd.read_csv(source).set_index("model")
        with archive.open("results/phase5_ranking_benchmark.csv") as source:
            ranking = pd.read_csv(source)
        with archive.open("results/phase5_rating_benchmark.csv") as source:
            rating_error = pd.read_csv(source)
    return movies, state, clusters, settings, ranking, rating_error


@st.cache_resource(show_spinner="Preparing the model for this sample viewer…")
def app_cf_graph(project, model, k):
    _, state, _, _, _, _ = app_data(project)
    vectors = state["centered"].T if model == "Item CF" else state["centered"]
    near, weights = nearest_graph(vectors, k)
    return graph_for_k(near, weights, k)


def known_user_cf(user, model):
    k = int(settings.loc[model, "k"])
    damping = float(settings.loc[model, "damping"])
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


def show_list(scores, excluded, size, score_label, *, source_genres=None):
    if source_genres is not None:
        scores = np.where(scores > 0, scores, -np.inf)
    indices = top_items(scores, state["popularity"], excluded, size)
    if not len(indices):
        st.info("No titles are available for this selection.")
        return
    results = movies.iloc[indices][["title", "genres"]].copy()
    results.columns = ["Movie", "Genres"]
    results.insert(0, "Rank", np.arange(1, len(results) + 1))
    parts = results.Genres.apply(lambda value: [] if value == "(no genres listed)" else value.split("|"))
    results["Genres"] = [" · ".join(genres) or "Unlisted" for genres in parts]
    values = scores[indices]
    fallback = ~np.isfinite(values)
    if source_genres is not None:
        reasons = [
            "Popular pick" if use_popularity else (
                "Shared genres: " + ", ".join(genre for genre in genres if genre in source_genres)
                if source_genres.intersection(genres) else "Related genres or tags"
            )
            for genres, use_popularity in zip(parts, fallback)
        ]
        results["Why it appears"] = reasons
    if fallback.any():
        st.caption(f"{fallback.sum()} popular picks fill gaps where the selected model found no match.")
    st.dataframe(
        results, hide_index=True, width="stretch", height="auto",
        column_config={"Rank": st.column_config.NumberColumn(width="small")},
    )
    scored = results[["Rank", "Movie"]].assign(
        **{score_label: np.where(fallback, np.nan, values)}
    )
    with st.expander("Recommendation scores and genre breakdown"):
        if score_label == "Match score":
            st.caption("The match score runs from 0 to 1. Higher means the movie shares more of the selected genres or tags.")
        elif score_label == "Rating adjustment":
            st.caption("The score is the model's adjustment to the sample viewer's average star rating. Higher values rank first.")
        else:
            st.caption("Popularity is the number of ratings a movie received in the training data.")
        st.dataframe(scored, hide_index=True, width="stretch",
                     column_config={score_label: st.column_config.NumberColumn(format="%.3f")})
        counts = parts.explode().dropna().value_counts().head(10)
        if not counts.empty:
            st.caption("A movie can count toward several genres.")
            st.bar_chart(counts.rename("Movies in this list"), horizontal=True, color="#297D79")


def show_content_list(picks, weights, features, size, excluded):
    metadata = movies.iloc[picks].genres
    genres = set("|".join(metadata[metadata.ne("(no genres listed)")]).split("|")) - {""}
    scores = seed_scores(picks, weights, state[features])
    show_list(scores, excluded, size, "Match score", source_genres=genres)


def answer_project_question(question, ranking, rating_error, clusters, state, movies):
    q = question.casefold()
    recommendation = re.search(r"\b(recommend(?:ations?)?|similar|matches?|related|movies? like)\b", q)
    if recommendation:
        normalize_title = lambda text: re.sub(r"[\W_]+", " ", text.casefold()).strip()
        query = f" {normalize_title(question)} "
        candidates = []
        for idx, title in enumerate(movies.title):
            full = normalize_title(title)
            short = normalize_title(re.sub(r"\s+\(\d{4}\)\s*$", "", title))
            if len(full) >= 3 and f" {full} " in query:
                candidates.append((len(full), state["popularity"][idx], -idx))
            elif len(short) >= 3 and f" {short} " in query:
                candidates.append((len(short), state["popularity"][idx], -idx))
        if candidates:
            movie = -max(candidates)[2]
            scores = seed_scores(np.array([movie]), np.ones(1), state["tfidf"])
            if not scores.any():
                return f"{movies.iloc[movie].title} has no usable genre/tag features. The app uses its popularity fallback."
            choices = top_items(scores.round(7), state["popularity"], [movie], 5)
            return f"Genre-and-tag matches for {movies.iloc[movie].title}: " + "; ".join(movies.iloc[choices].title) + ". Source: fitted MovieLens content vectors."
    aliases = {
        "Hybrid CF": r"hybrid cf|hybrid collaborative filtering",
        "User CF": r"user cf|user.based collaborative filtering|similar viewers",
        "Item CF": r"item cf|item.based collaborative filtering",
        "Popularity": r"popularity|most.rated movies",
        "Genre profile": r"genre profile|genres.only",
        "Genre + tag TF-IDF": r"tf.idf|genres and tags",
        "Global mean": r"global mean", "User mean": r"user mean", "Item mean": r"item mean",
    }
    named = next((name for name, pattern in aliases.items() if re.search(r"\b(?:" + pattern + r")\b", q)), None)
    count_text = re.sub(r"[^\w]+", " ", q)
    count = re.search(
        r"\b(?:how many|number of|count of|total(?: number of)?)\s+"
        r"(?:(?:distinct|cleaned|catalog|training|train|held out|test|star|rating|observed|fitting|movie|data)\s+){0,3}"
        r"(rows?|records?|entries|observations?|samples?|ratings?|interactions?|films?|titles?|movies?|viewers?|users?)\b",
        count_text,
    )
    size_question = re.search(
        r"\b(?:(?:row|record|observation) count|(?:dataset|data set|(?:training|train|fitting|test|held out) (?:set|sample)|sample) size|"
        r"size of (?:the )?(?:dataset|data set|(?:training|train|fitting|test|held out) set)|"
        r"how (?:big|large) is (?:the |your )?(?:dataset|data set|(?:training|train|fitting|test|held out) set))\b",
        count_text,
    )
    if count or size_question:
        entity = count[1] if count else "rows"
        if re.fullmatch(r"viewers?|users?", entity):
            return f"There are {len(state['users']):,} viewers in the fitting matrix."
        if re.fullmatch(r"films?|titles?|movies?", entity):
            return f"The catalog contains {len(state['items']):,} cleaned movie titles."
        training = state["ratings"].nnz
        test = int(rating_error.test_ratings.iloc[0])
        if re.search(r"\b(?:test|testing|held out|holdout)\b", count_text):
            return f"The held-out test set has {test:,} rating rows."
        if re.search(r"\b(?:train|training|fitting|fit)\b", count_text):
            return f"The training set has {training:,} observed rating rows."
        return (f"The cleaned ratings dataset has {training+test:,} rows: "
                f"{training:,} training rows and {test:,} held-out test rows.")
    if re.search(r"\b(rmse|mae|rating (error|prediction)|predict\w* (star )?ratings?|star ratings?|rating accuracy)\b", q):
        metric = "mae" if "mae" in q and "rmse" not in q else "rmse"
        high = bool(re.search(r"\b(highest|worst|largest)\b", q))
        rows = rating_error.loc[rating_error.model.eq(named)] if named else rating_error
        if rows.empty:
            return f"{named} has no measured star-rating error in this benchmark."
        row = rows.loc[rows[metric].idxmax() if high else rows[metric].idxmin()]
        other = "mae" if metric == "rmse" else "rmse"
        order = "" if named else "highest " if high else "lowest "
        return (f"{row.model} has {order}held-out {metric.upper()} ({row[metric]:.4f}). "
                f"Its {other.upper()} is {row[other]:.4f} across {int(row.test_ratings):,} held-out ratings. "
                "Source: Phase 5 rating benchmark.")
    if re.search(r"\b(coverage|reach|catalog exposure|variety|diversity|ndcg|ranking|ranked|precision|recall|best (model|recommender)|top model)\b", q):
        metrics = {
            r"variety|diversity": ("genre_distance", "mean genre distance"),
            r"coverage|reach|catalog exposure": ("coverage_pct", "catalog coverage"),
            r"precision": ("precision", "Precision@10"),
            r"recall": ("recall", "Recall@10"),
        }
        metric, label = next((values for pattern, values in metrics.items() if re.search(pattern, q)), ("ndcg", "NDCG@10"))
        low = bool(re.search(r"\b(lowest|worst|smallest)\b", q))
        rows = ranking.loc[ranking.model.eq(named)] if named else ranking
        if rows.empty:
            return f"{named} has no measured ranking result in this benchmark."
        row = rows.loc[rows[metric].idxmin() if low else rows[metric].idxmax()]
        score = f"{row[metric]:.2f}%" if metric == "coverage_pct" else f"{row[metric]:.4f}"
        order = "" if named else "lowest " if low else "highest "
        return f"{row.model} recorded {order}{label} of {score} across {int(row.users):,} evaluable viewers. Source: Phase 5 retrospective ranking benchmark."
    if re.search(r"\b(clusters?|audience|segments?|viewer groups?|silhouette)\b", q):
        grouped = clusters.cluster_name.value_counts().sort_index()
        return f"{len(grouped)} audience groups. " + "; ".join(f"{name}: {count} viewers" for name, count in grouped.items()) + ". Source: the team’s audience profiles."
    if re.search(r"\b(dataset|sparsity|interactions|matrix|training ratings)\b", q):
        if re.search(r"\b(test|held.out)\b", q) and re.search(r"ratings?|interactions?", q):
            return f"The rating benchmark evaluates {int(rating_error.test_ratings.iloc[0]):,} held-out ratings. Source: Phase 5 rating benchmark."
        users, items = state["ratings"].shape
        observed = state["ratings"].nnz
        return f"The fitting matrix has {users:,} viewers, {items:,} films and {observed:,} observed ratings. It is {1-observed/(users*items):.2%} sparse. Source: MovieLens fitting data."
    if recommendation:
        return "Include a MovieLens title, such as “What movies match Toy Story?”"
    return "I don’t have project evidence for that question. Ask about a benchmark metric, audience group, dataset size, or a named movie."


def simulate_profile(state, picks, stars, feature):
    positive = np.asarray(stars) >= 3.5
    scores = (seed_scores(np.asarray(picks)[positive], np.asarray(stars)[positive] - 2.5, state[feature])
              if positive.any() else state["popularity"])
    fallback = not positive.any() or not scores.any()
    if fallback:
        scores = state["popularity"]
    return top_items(scores.round(7), state["popularity"], picks, 10), fallback


def show_assistant(movies, state, clusters, ranking, rating_error):
    st.subheader("Ask MovieLens")
    st.caption("Ask about model scores, audience groups, the dataset, or a named movie.")
    questions = [
        "Which model had the best ranking quality?", "Which model predicts star ratings most accurately?",
        "What are the audience groups like?", "What movies match Toy Story?",
    ]
    def use_example():
        st.session_state["bonus_question"] = st.session_state["bonus_example"]
    with st.expander("Example questions"):
        st.selectbox("Choose a question to try", questions, index=None, key="bonus_example", on_change=use_example)
    with st.form("project_assistant"):
        question = st.text_input("Your question", max_chars=240, key="bonus_question")
        ask = st.form_submit_button("Ask", type="primary")
    if ask:
        asked = question.strip()
        st.session_state["bonus_answer"] = (asked, answer_project_question(asked, ranking, rating_error, clusters, state, movies)) if asked else None
    if st.session_state.get("bonus_answer"):
        asked, response = st.session_state["bonus_answer"]
        st.caption(asked)
        st.write(response)
    elif ask:
        st.info("Enter a question or choose an example.")


def show_simulator(movies, state, catalog, title_labels):
    st.subheader("What-if lab")
    st.caption("The two rankings update when you change a rating or the feature source.")
    scenarios = {
        "Raise Toy Story from 3 to 5 stars": ((1,480), (3.0,4.0), (5.0,4.0), ("genres","genres")),
        "Add tags to the genres baseline": ((1,480), (4.0,4.0), (4.0,4.0), ("genres","tfidf")),
        "Lower Jumanji from 4 to 2 stars": ((2,1), (4.0,2.0), (2.0,2.0), ("genres","genres")),
    }
    scenario = st.selectbox("Demo scenario", list(scenarios))
    prefix = f"bonus_{list(scenarios).index(scenario)}"
    item_ids, before, after, sources = scenarios[scenario]
    feature_names = {"genres": "Genres", "tfidf": "Genres and tags"}
    st.caption("Only ratings of at least 3.5 stars shape the profile. The team’s popularity baseline is used without usable liked movies.")
    picks = [st.selectbox(f"Movie {i+1}", catalog, index=catalog.index(state["items"].get_loc(mid)),
                          format_func=title_labels.get, key=f"{prefix}_movie_{i}") for i, mid in enumerate(item_ids)]
    fields = []
    for col, label, defaults, default_source in zip(st.columns(2), ("Original", "What-if"), (before, after), sources):
        with col:
            st.markdown(f"**{label}**")
            stars = [st.slider(f"{label} rating for movie {i+1}", .5, 5.0, value, .5,
                               key=f"{prefix}_{label}_{i}") for i,value in enumerate(defaults)]
            feature = st.selectbox(f"{label} features", list(feature_names), index=list(feature_names).index(default_source),
                                   format_func=feature_names.get, key=f"{prefix}_{label}_features")
            fields.append((stars,feature))
    if len(set(picks)) != 2:
        st.warning("Choose two different movies.")
        return
    result = [simulate_profile(state, picks, *settings) for settings in fields]
    if result:
        titles = []
        for col,label,(indices,fallback) in zip(st.columns(2),("Original top 10","What-if top 10"),result):
            with col:
                st.markdown(f"**{label}**")
                st.caption("Training popularity" if fallback else "Content profile")
                st.dataframe(pd.DataFrame({"Rank": range(1,11),"Movie":movies.iloc[indices].title.to_numpy()}),
                             hide_index=True,width="stretch")
            titles.append(set(indices))
        shared = len(titles[0] & titles[1])
        st.metric("Titles in both lists", f"{shared} / 10")
        st.bar_chart(pd.Series({"Shared":shared,"New in the what-if list":10-shared},name="Titles"))
        st.caption("Compare the ranks and overlap to see model sensitivity. This simulation does not establish causation.")


if __name__ == "__main__":
    st.set_page_config(page_title="MovieLens Recommender", page_icon="🎬", layout="centered")
    st.title("MovieLens Recommender")
    st.write("Find something to watch by picking a movie you like or rating a few you’ve seen.")
    try:
        movies, state, clusters, settings, ranking, rating_error = app_data(root)
    except (OSError, KeyError, ValueError):
        st.error("The MovieLens data could not be loaded. Reload this page. For a local run, check that both project archives and the audience CSV are beside the app.")
        st.stop()

    title_labels = movies.title.to_dict()
    catalog = sorted(title_labels, key=lambda index: title_labels[index].casefold())
    example = state["items"].get_loc(1)
    discovery, audiences, evaluation, assistant_lab, what_if_lab = st.tabs(["Find movies", "Audience insights", "Compare models", "Ask MovieLens", "What-if lab"])

    with discovery:
        mode = st.radio("How do you want to find movies?", ["Pick one movie", "Rate movies you’ve seen"], horizontal=True)
        with st.expander("Recommendation settings"):
            size = st.slider("Number of recommendations", min_value=5, max_value=20, value=10)
            source = st.radio("Match using", ["Genres and tags", "Genres only"], horizontal=True,
                              help="Tags add descriptions such as mood and theme when viewers provided them.")
        features = "tfidf" if source == "Genres and tags" else "genres"

        if mode == "Pick one movie":
            seed = st.selectbox("Pick a movie you like", catalog, index=catalog.index(example), format_func=title_labels.get,
                                help="Type part of the title or its release year to search.")
            if seed is not None:
                st.subheader(f"More like {title_labels[seed]}")
                st.caption("Pick another title to update this list. The movie you picked is excluded.")
                show_content_list([seed], np.ones(1), features, size, [seed])
            else:
                st.info("Pick a movie to see recommendations.")
        else:
            picks = st.multiselect("Choose up to five movies you’ve seen", catalog, max_selections=5,
                                   format_func=title_labels.get)
            if not picks:
                st.info("Add a movie to see a rating control. Try giving a favorite at least 3.5 stars.")
            else:
                with st.form("preferences"):
                    st.caption("Ratings of 3.5 stars and up guide the recommendations. Every movie you add is excluded from the list.")
                    ratings = np.array([
                        st.select_slider(f"Stars for {title_labels[pick]}", options=[v / 2 for v in range(1, 11)],
                                         value=4.0, key=f"stars_{pick}")
                        for pick in picks
                    ])
                    submitted = st.form_submit_button("Recommend movies", type="primary")
                if submitted:
                    st.session_state["rated_movies_result"] = (tuple(picks), ratings)
                saved = st.session_state.get("rated_movies_result")
                if saved is not None and saved[0] == tuple(picks):
                    ratings = saved[1]
                    positive = ratings >= 3.5
                    st.subheader("Your recommendations")
                    if positive.any():
                        st.caption("Based on the genres and tags of movies you liked." if features == "tfidf"
                                   else "Based on the genres of movies you liked.")
                        show_content_list(np.asarray(picks)[positive], ratings[positive] - 2.5, features, size, picks)
                    else:
                        st.caption("You rated every selected movie below 3.5 stars. Here are popular movies you haven’t selected.")
                        show_list(state["popularity"], picks, size, "Number of ratings")

    with audiences:
        st.subheader("How viewing habits differ")
        st.write("Explore three groups found in the rating histories of 610 MovieLens viewers.")
        counts = clusters.cluster_name.value_counts().rename("Viewers")
        st.bar_chart(counts, horizontal=True, color="#297D79")
        segment = st.selectbox("Choose a viewer group", counts.index.tolist())
        profile = clusters[clusters.cluster_name.eq(segment)]
        metrics = st.columns(3)
        metrics[0].metric("Viewers", len(profile))
        metrics[1].metric("Average stars", f"{profile.user_mean_rating.mean():.2f} / 5")
        metrics[2].metric("Average release year", f"{profile.avg_release_year.mean():.0f}")
        preferences = profile.filter(regex="^pref_").mean()
        preferences.index = preferences.index.str.removeprefix("pref_").str.replace("_", " ").str.title()
        st.subheader("Genres this group rates higher or lower")
        st.caption("Positive bars show genres this group tends to rate above its own average. Negative bars show the reverse.")
        st.bar_chart(preferences.sort_values().rename("Difference from usual star rating"), horizontal=True, color="#297D79")
        st.caption("These groups overlap. The clustering separation score (silhouette) was 0.079.")

    with evaluation:
        st.subheader("How well the models recommended movies")
        st.write("We hid each viewer’s later ratings, then checked what each model put in its first ten recommendations.")
        metric = st.selectbox("Choose a measure", list(METRICS), format_func=lambda value: METRICS[value][0])
        st.caption(METRICS[metric][1])
        st.bar_chart(ranking.set_index("model")[metric].rename(METRICS[metric][0].split(" (")[0]),
                     horizontal=True, color="#297D79")
        with st.expander("See the full evaluation tables"):
            st.markdown("**Ranking quality · 591 viewers with a relevant held-out movie**")
            st.dataframe(ranking.round(4).rename(columns={key: label[0] for key, label in METRICS.items()}),
                         hide_index=True, width="stretch")
            st.markdown("**Star-rating prediction · 19,938 held-out ratings**")
            st.caption("RMSE and MAE summarize star-rating errors. Lower is better.")
            st.dataframe(rating_error.round(4), hide_index=True, width="stretch")

        st.subheader("Try a model with a sample viewer")
        st.caption("Sample viewers are anonymous rating histories from MovieLens. You can use the default viewer.")
        selected = st.selectbox("Sample viewer", state["users"].tolist(), format_func=lambda uid: f"Viewer {uid}")
        model = st.selectbox("Recommendation method", list(MODEL_NAMES), format_func=MODEL_NAMES.get,
                             help="The first option combines recommendations based on similar viewers and on related movies.")
        if st.button("Run this model", type="primary"):
            user = state["users"].get_loc(selected)
            excluded = state["observed"][user].indices
            if model == "Hybrid CF":
                scores = hybrid_scores(known_user_cf(user, "User CF"), known_user_cf(user, "Item CF"),
                                       float(settings.loc[model, "item_weight"]))
                score_label = "Rating adjustment"
            elif model in {"User CF", "Item CF"}:
                scores = known_user_cf(user, model)
                score_label = "Rating adjustment"
            elif model == "Popularity":
                scores = state["popularity"]
                score_label = "Number of ratings"
            else:
                rated = state["ratings"][user]
                positive = rated.data >= 3.5
                picks = rated.indices[positive] if positive.any() else rated.indices
                weights = rated.data[positive] - 2.5 if positive.any() else np.ones(len(picks))
                features = state["genres" if model == "Genre profile" else "tfidf"]
                scores = seed_scores(picks, weights, features)
                score_label = "Match score"
            st.session_state["model_result"] = (selected, model, scores, excluded, score_label)

        saved = st.session_state.get("model_result")
        if saved is not None and saved[:2] == (selected, model):
            _, _, scores, excluded, score_label = saved
            st.subheader(f"Recommendations for viewer {selected}")
            st.caption(f"Method: {MODEL_NAMES[model]}. Movies already rated by the viewer are excluded.")
            show_list(scores, excluded, 10, score_label)

    with assistant_lab:
        show_assistant(movies, state, clusters, ranking, rating_error)

    with what_if_lab:
        show_simulator(movies, state, catalog, title_labels)

    st.caption("Data: GroupLens MovieLens ml-latest-small. AIE323 Data Mining · Project 5.")
