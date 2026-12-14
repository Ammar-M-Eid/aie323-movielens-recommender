"""Rebuild the browser bonus from the same MovieLens fitting data as Streamlit."""
import json
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from streamlit_app import build_training_state, load_project


def build_snapshot(root):
    movies, genres, tags, train, _ = load_project(root)
    state = build_training_state(train, movies, genres, tags)
    vectors = state["tfidf"].tocsr()
    vectors.sort_indices()
    rows = []
    for i, movie in enumerate(state["items"]):
        a, b = vectors.indptr[i:i + 2]
        values = [part for column, weight in zip(vectors.indices[a:b], vectors.data[a:b])
                  for part in (int(column), round(float(weight), 9))]
        rows.append([int(movie), values])
    with ZipFile(root / "Phase5_Deliverables.zip") as archive:
        def benchmark(name):
            with archive.open(f"results/{name}.csv") as table:
                return pd.read_csv(table).to_dict(orient="records")
        ranking = benchmark("phase5_ranking_benchmark")
        rating = benchmark("phase5_rating_benchmark")
    clusters = pd.read_csv(root / "user_clusters.csv")
    sizes = clusters.groupby("cluster_name").size().reset_index(name="viewers")
    clustering = pd.read_csv(root / "kmeans_k_evaluation.csv")
    silhouette = float(clustering.loc[clustering["k"].eq(len(sizes)), "silhouette_score"].iloc[0])
    users, items = state["ratings"].shape
    ratings = state["ratings"].nnz
    return {
        "tfidf": rows, "rating": rating, "ranking": ranking, "audience": sizes.to_dict(orient="records"),
        "fit": {"viewers": users, "movies": items, "ratings": ratings,
                "sparsity_pct": 100 * (1 - ratings / (users * items)), "silhouette": silhouette},
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    output = root / "bonus_snapshot.json"
    snapshot = build_snapshot(root)
    output.write_bytes((json.dumps(snapshot, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n").encode())
    print(f"Exported {snapshot['fit']['movies']:,} fitted MovieLens vectors plus benchmark evidence.")
