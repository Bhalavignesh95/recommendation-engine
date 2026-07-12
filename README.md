# Movie / Product Recommendation Engine

A FastAPI-based recommendation system supporting three approaches: collaborative filtering, content-based filtering, and hybrid.

## Algorithms

| Method                 | Technique                          | Use Case                         |
|------------------------|------------------------------------|----------------------------------|
| Collaborative Filtering | SVD (Matrix Factorization)         | "Users who liked this also liked" |
| Content-Based Filtering | TF-IDF + Cosine Similarity on genres | "More like this"                 |
| Hybrid                 | Weighted combination (70/30)        | Best overall accuracy            |

## Quick Start

```bash
docker-compose up --build
```

Open http://localhost:8001/docs

## API

| Method | Endpoint                          | Description                       |
|--------|-----------------------------------|-----------------------------------|
| GET    | `/movies?q=matrix`                | Search movies                     |
| GET    | `/recommend/collaborative/{uid}`  | CF recommendations for user       |
| GET    | `/recommend/content/{title}`      | CB recommendations by movie title |
| GET    | `/recommend/hybrid/{uid}`         | Hybrid recommendations for user   |

### Example

```bash
# Collaborative: recommend 5 movies for user 1
curl http://localhost:8001/recommend/collaborative/1?n=5

# Content-based: recommend movies similar to "Inception"
curl "http://localhost:8001/recommend/content/Inception?n=5"
```

## Customization

- Replace `movies.csv` and `ratings.csv` in `data/` with your own dataset
- Adjust SVD hyperparameters (`n_factors`, `reg_all`) in `train_collaborative()`
- Extend content features beyond genres (add tags, descriptions, cast, etc.)
