import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Sample data - no CSV needed
data = {
    'message': [
        'Win free money now click here',
        'Congratulations you won a lottery',
        'Get cheap loan offer today',
        'Free prize claim your reward',
        'Hey are we meeting tomorrow?',
        'Can you send me the notes?',
        'Lets have lunch today',
        'Did you finish the homework?',
        'Project meeting at 5pm today',
        'Happy birthday have a great day',
        'You won 10000 dollars click now',
        'Limited offer buy now and save',
        'Please check your assignment',
        'Mom called me yesterday',
        'Your order has been shipped',
    ],
    'label': [1,1,1,1,0,0,0,0,0,0,1,1,0,0,0] # 1 = Spam, 0 = Ham
}
df = pd.DataFrame(data)

X = df['message']
y = df['label']

vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_vectorized, y, test_size=0.3, random_state=42)

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f} %")
print("\n", classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

# Test your own message
def predict_msg(msg):
    vec = vectorizer.transform([msg])
    pred = model.predict(vec)[0]
    print(f"'{msg}' -> {'SPAM 🚨' if pred == 1 else 'HAM ✅'}")

predict_msg("Win free iPhone now")
predict_msg("Are we meeting today?")
