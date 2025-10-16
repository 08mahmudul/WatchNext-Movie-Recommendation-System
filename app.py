from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

app = Flask(__name__)


# Load dataset

movies = pd.read_csv("movies.csv")
tags = pd.read_csv("tags.csv")
ratings = pd.read_csv("ratings.csv")

# Merge tags with movies
tags_grouped = tags.groupby("movieId")["tag"].apply(lambda x: " ".join(x)).reset_index()
movies = movies.merge(tags_grouped, on="movieId", how="left")
movies["tag"] = movies["tag"].fillna("")
movies["content"] = movies["genres"].fillna("") + " " + movies["tag"]

# Add rating stats
rating_stats = ratings.groupby("movieId")["rating"].agg(["mean", "count"]).reset_index()
rating_stats.columns = ["movieId", "avg_rating", "num_ratings"]
movies = movies.merge(rating_stats, on="movieId", how="left")
movies["avg_rating"] = movies["avg_rating"].fillna(0).round(2)
movies["num_ratings"] = movies["num_ratings"].fillna(0).astype(int)

# TF-IDF + Cosine similarity
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["content"])
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

# Movie index mapping
indices = pd.Series(movies.index, index=movies["title"]).drop_duplicates()



# Recommendation function

def get_recommendations(title, n=5):
    title = title.strip()
    if title not in indices:
        return pd.DataFrame([{"title": f"Movie '{title}' not found", "avg_rating": "", "num_ratings": ""}])
    
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:n+1]
    movie_indices = [i[0] for i in sim_scores]
    
    return movies.iloc[movie_indices][["title", "avg_rating", "num_ratings"]]



# Flask Routes

@app.route("/", methods=["GET", "POST"])
def index():
    recommendations = None
    movie_title = ""
    if request.method == "POST":
        movie_title = request.form["movie"]
        recommendations = get_recommendations(movie_title, n=5)
    return render_template("index.html", movie=movie_title, recommendations=recommendations)


if __name__ == "__main__":
    app.run(debug=True)
