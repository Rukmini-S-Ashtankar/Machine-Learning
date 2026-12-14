import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sample data - no CSV needed
data = {
    'title': [
        'Avengers', 'Iron Man', 'Thor', 'Captain America', 'Spider Man',
        'Batman', 'Joker', 'Superman', 'Wonder Woman', 'Aquaman',
        'Interstellar', 'Inception', 'Dunkirk', 'Tenet', 'Avatar'
    ],
    'genre': [
        'action superhero marvel', 'action superhero marvel', 'action superhero marvel',
        'action superhero marvel', 'action superhero marvel',
        'action superhero dc dark', 'action crime dc dark', 'action superhero dc',
        'action superhero dc', 'action superhero dc',
        'sci-fi space drama', 'sci-fi thriller mindbending', 'war drama history',
        'sci-fi thriller mindbending', 'sci-fi space adventure'
    ]
}
df = pd.DataFrame(data)

vectorizer = CountVectorizer()
genre_matrix = vectorizer.fit_transform(df['genre'])

similarity = cosine_similarity(genre_matrix)

def recommend(movie_name):
    movie_name = movie_name.lower()
    if movie_name not in df['title'].str.lower().values:
        print("Movie not found! Try another one.")
        return

    idx = df[df['title'].str.lower() == movie_name].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print(f"\nBecause you watched '{df['title'][idx]}', you may also like:")
    for i, score in scores[1:4]:
        print(f"-> {df['title'][i]} (Similarity: {score:.2f})")

# Try it
recommend('Avengers')
recommend('Inception')
recommend('Batman')
