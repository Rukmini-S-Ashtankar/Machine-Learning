import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Sample data - no CSV needed
data = {
    'review': [
        'I love this movie, amazing acting',
        'Best product ever, highly recommended',
        'This is wonderful, I am so happy',
        'Great service, very satisfied',
        'Awesome experience, will come again',
        'I hate this, worst movie ever',
        'Terrible product, waste of money',
        'Very bad service, very disappointed',
        'Awful experience, never again',
        'This is boring and useless',
        'I really enjoyed this film',
        'Excellent quality, loved it',
        'Horrible, I want my money back',
        'Not good at all, very poor',
        'Fantastic, super happy with it',
    ],
    'sentiment': [1,1,1,1,1,0,0,0,0,0,1,1,0,0,1] # 1 = Positive, 0 = Negative
}
df = pd.DataFrame(data)

X = df['review']
y = df['sentiment']

vectorizer = TfidfVectorizer()
X_vectorized = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_vectorized, y, test_size=0.3, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f} %")

# Test your own review
def predict_sentiment(text):
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    print(f"'{text}' -> {'POSITIVE 😊' if pred == 1 else 'NEGATIVE 😡'}")

predict_sentiment("I love this product")
predict_sentiment("This is terrible and boring")
predict_sentiment("Amazing movie, loved it")
