import os
import pickle
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
import uvicorn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split

app = FastAPI(title="Recommendation Engine")

DATA_DIR = Path("./data")
MODEL_DIR = Path("./models")
MOVIES_FILE = DATA_DIR / "movies.csv"
RATINGS_FILE = DATA_DIR / "ratings.csv"

movies_df = None
ratings_df = None
svd_model = None
tfidf_matrix = None
cosine_sim = None
indices = None

def load_data():
    global movies_df, ratings_df
    if MOVIES_FILE.exists():
        movies_df = pd.read_csv(MOVIES_FILE)
    else:
        movies_df = pd.DataFrame({
            "movieId": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "title": [
                "The Matrix", "Inception", "Interstellar", "The Dark Knight",
                "Fight Club", "Pulp Fiction", "Forrest Gump", "The Shawshank Redemption",
                "Goodfellas", "The Godfather"
            ],
            "genres": [
                "Action Sci-Fi", "Action Sci-Fi Thriller", "Sci-Fi Drama Adventure",
                "Action Crime Drama", "Drama Thriller", "Crime Drama",
                "Drama Romance", "Drama", "Crime Drama", "Crime Drama"
            ]
        })
        movies_df.to_csv(MOVIES_FILE, index=False)

    if RATINGS_FILE.exists():
        ratings_df = pd.read_csv(RATINGS_FILE)
    else:
        np.random.seed(42)
        n_ratings = 50
        ratings_df = pd.DataFrame({
            "userId": np.random.randint(1, 6, n_ratings),
            "movieId": np.random.randint(1, 11, n_ratings),
            "rating": np.random.uniform(1, 5, n_ratings).round(1),
        })
        ratings_df = ratings_df.drop_duplicates(subset=["userId", "movieId"])
        ratings_df.to_csv(RATINGS_FILE, index=False)

def train_collaborative():
    global svd_model
    if ratings_df is None or ratings_df.empty:
        return False

    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(ratings_df[["userId", "movieId", "rating"]], reader)
    trainset, _ = train_test_split(data, test_size=0.2, random_state=42)

    svd_model = SVD(n_factors=100, reg_all=0.02, random_state=42)
    svd_model.fit(trainset)

    MODEL_DIR.mkdir(exist_ok=True)
    with open(MODEL_DIR / "svd_model.pkl", "wb") as f:
        pickle.dump(svd_model, f)
    return True

def train_content_based():
    global tfidf_matrix, cosine_sim, indices
    if movies_df is None or movies_df.empty:
        return False

    tfidf = TfidfVectorizer(stop_words="english")
    movies_df["genres"] = movies_df["genres"].fillna("")
    tfidf_matrix = tfidf.fit_transform(movies_df["genres"])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    indices = pd.Series(movies_df.index, index=movies_df["title"]).drop_duplicates()
    return True

def load_models():
    global svd_model
    pkl_path = MODEL_DIR / "svd_model.pkl"
    if pkl_path.exists():
        with open(pkl_path, "rb") as f:
            svd_model = pickle.load(f)

@app.on_event("startup")
async def startup():
    load_data()
    load_models()
    if svd_model is None:
        train_collaborative()
    train_content_based()

@app.get("/health")
def health():
    return {
        "status": "ok",
        "movies": len(movies_df) if movies_df is not None else 0,
        "ratings": len(ratings_df) if ratings_df is not None else 0,
        "collaborative_loaded": svd_model is not None,
        "content_loaded": cosine_sim is not None,
    }

@app.get("/movies")
def get_movies(q: Optional[str] = Query(None)):
    if movies_df is None:
        raise HTTPException(503, "Data not loaded")
    df = movies_df
    if q:
        df = df[df["title"].str.contains(q, case=False, na=False)]
    return df.to_dict(orient="records")

@app.get("/recommend/collaborative/{user_id}")
def recommend_collaborative(user_id: int, n: int = Query(5, ge=1, le=20)):
    if svd_model is None:
        raise HTTPException(503, "Collaborative model not trained")
    if movies_df is None:
        raise HTTPException(503, "Movies data not loaded")

    all_movie_ids = movies_df["movieId"].tolist()
    rated_ids = set()
    if ratings_df is not None:
        rated_ids = set(ratings_df[ratings_df["userId"] == user_id]["movieId"].tolist())

    predictions = []
    for movie_id in all_movie_ids:
        pred = svd_model.predict(user_id, movie_id)
        predictions.append((movie_id, pred.est))

    predictions.sort(key=lambda x: x[1], reverse=True)
    top = [mid for mid, _ in predictions[:n + len(rated_ids)] if mid not in rated_ids][:n]

    results = movies_df[movies_df["movieId"].isin(top)]
    results = results.set_index("movieId").loc[top].reset_index()
    return {
        "user_id": user_id,
        "recommendations": results.to_dict(orient="records"),
        "method": "collaborative_filtering"
    }

@app.get("/recommend/content/{title}")
def recommend_content(title: str, n: int = Query(5, ge=1, le=20)):
    if cosine_sim is None or indices is None:
        raise HTTPException(503, "Content-based model not trained")

    if title not in indices:
        raise HTTPException(404, f"Movie '{title}' not found")

    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1: n + 1]
    movie_indices = [i[0] for i in sim_scores]

    results = movies_df.iloc[movie_indices]
    return {
        "based_on": title,
        "recommendations": results.to_dict(orient="records"),
        "method": "content_based_filtering"
    }

@app.get("/recommend/hybrid/{user_id}")
def recommend_hybrid(user_id: int, n: int = Query(5, ge=1, le=20)):
    if svd_model is None or cosine_sim is None:
        raise HTTPException(503, "Models not loaded")

    all_movies = movies_df.copy()
    rated_ids = set()
    if ratings_df is not None:
        rated_ids = set(ratings_df[ratings_df["userId"] == user_id]["movieId"].tolist())

    predictions = []
    for _, row in all_movies.iterrows():
        cf_score = svd_model.predict(user_id, row["movieId"]).est
        title = row["title"]
        recs_content = recommend_content_internal(title, 5)
        content_ids = [r["movieId"] for r in recs_content]
        cb_score = sum(1 for mid in content_ids if mid not in rated_ids) / 5.0
        hybrid_score = 0.7 * cf_score + 0.3 * (cb_score * 5)
        predictions.append((row["movieId"], hybrid_score))

    predictions.sort(key=lambda x: x[1], reverse=True)
    top = [mid for mid, _ in predictions[:n + len(rated_ids)] if mid not in rated_ids][:n]

    results = movies_df[movies_df["movieId"].isin(top)]
    results = results.set_index("movieId").loc[top].reset_index()
    return {
        "user_id": user_id,
        "recommendations": results.to_dict(orient="records"),
        "method": "hybrid (70% collaborative + 30% content)"
    }

def recommend_content_internal(title: str, n: int):
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1: n + 1]
    movie_indices = [i[0] for i in sim_scores]
    return movies_df.iloc[movie_indices].to_dict(orient="records")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
