from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load dataset - no CSV needed
data = load_breast_cancer()
X, y = data.data, data.target

# 0 = Malignant, 1 = Benign
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f} %")
print("\n", classification_report(y_test, y_pred, target_names=data.target_names))

# Predict for first patient in test set
print("Prediction for first test patient:", "Benign" if y_pred[0] == 1 else "Malignant")
