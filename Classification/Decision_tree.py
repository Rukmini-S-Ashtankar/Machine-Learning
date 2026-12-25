
# Decision Tree Classification

import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)


# 1. Load the Wine dataset
wine = load_wine()

X = wine.data
y = wine.target

# 2. Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Create Decision Tree model
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=4,
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=42
)

# 4. Train the model
model.fit(X_train, y_train)

# 5. Make predictions
y_pred = model.predict(X_test)

# 6. Evaluate model performance
accuracy = accuracy_score(y_test, y_pred)

print("Decision Tree Classification Results")
print("-" * 40)
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=wine.target_names
))

# 7. Display confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=wine.target_names,
    cmap="Blues"
)

plt.title("Decision Tree - Confusion Matrix")
plt.tight_layout()
plt.show()

# 8. Visualize the Decision Tree
plt.figure(figsize=(18, 10))

plot_tree(
    model,
    feature_names=wine.feature_names,
    class_names=wine.target_names,
    filled=True,
    rounded=True,
    fontsize=8
)

plt.title("Decision Tree Visualization")
plt.show()

# 9. Display feature importance
importances = model.feature_importances_

print("\nTop 5 Important Features:")

for index in importances.argsort()[::-1][:5]:
    print(
        f"{wine.feature_names[index]}: "
        f"{importances[index]:.4f}"
    )

