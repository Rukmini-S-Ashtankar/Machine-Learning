
# K-Nearest Neighbors (KNN) Classification

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# 1. Load the Iris dataset
iris = load_iris()

X = iris.data
y = iris.target

# 2. Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Create KNN model with feature scaling
knn_model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(
        n_neighbors=5,
        weights="distance",
        metric="euclidean",
        n_jobs=-1
    ))
])

# 4. Train the model
knn_model.fit(X_train, y_train)

# 5. Make predictions
y_pred = knn_model.predict(X_test)

# 6. Evaluate model performance
accuracy = accuracy_score(y_test, y_pred)

print("KNN Classification Results")
print("-" * 35)
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=iris.target_names
))

# 7. Display confusion matrix
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=iris.target_names
)


# 8. Predict a new flower
new_flower = np.array([[5.1, 3.5, 1.4, 0.2]])

prediction = knn_model.predict(new_flower)

print("\nNew Flower Prediction:")
print("Predicted Species:", iris.target_names[prediction[0]])

disp.plot(cmap="Blues")
plt.title("KNN - Confusion Matrix")
plt.tight_layout()
plt.show()
