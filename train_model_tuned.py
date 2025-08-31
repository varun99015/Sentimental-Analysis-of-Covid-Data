import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score

# Load processed data
df = pd.read_csv("processed_tweets.csv")
df["cleaned_tweet"] = df["cleaned_tweet"].fillna("")  # Fix NaN issue
# Convert text to numerical features using TF-IDF
vectorizer = TfidfVectorizer(max_features=500)  # Limit to 500 features for efficiency
X = vectorizer.fit_transform(df["cleaned_tweet"])
y = np.where(df["sentiment"] > 0, 1, 0)  # Convert sentiment polarity to binary (positive or negative)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Hyperparameter tuning for KNN
knn_params = {"n_neighbors": [3, 5, 7, 9, 11]}
knn = GridSearchCV(KNeighborsClassifier(), knn_params, cv=5)
knn.fit(X_train, y_train)

# Hyperparameter tuning for Logistic Regression
logreg_params = {"C": [0.01, 0.1, 1, 10, 100]}
logreg = GridSearchCV(LogisticRegression(max_iter=500), logreg_params, cv=5)
logreg.fit(X_train, y_train)

# Best models
best_knn = knn.best_estimator_
best_logreg = logreg.best_estimator_

# Predictions
knn_preds = best_knn.predict(X_test)
logreg_preds = best_logreg.predict(X_test)

# Accuracy scores
knn_acc = accuracy_score(y_test, knn_preds)
logreg_acc = accuracy_score(y_test, logreg_preds)

print(f"🔹 Best K for KNN: {knn.best_params_['n_neighbors']} | Accuracy: {knn_acc:.2f}")
print(f"🔹 Best C for Logistic Regression: {logreg.best_params_['C']} | Accuracy: {logreg_acc:.2f}")

# Visualization
models = ["KNN", "Logistic Regression"]
accuracy = [knn_acc, logreg_acc]

plt.figure(figsize=(6, 4))
sns.barplot(x=models, y=accuracy, palette="coolwarm")
plt.xlabel("Model")
plt.ylabel("Accuracy")
plt.title("Model Performance Comparison")
plt.ylim(0.5, 1)
plt.show()
