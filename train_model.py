import pandas as pd  
from sklearn.model_selection import train_test_split  
from sklearn.neighbors import KNeighborsClassifier  
from sklearn.linear_model import LogisticRegression  
from sklearn.metrics import accuracy_score  
from sklearn.feature_extraction.text import TfidfVectorizer  

# Load preprocessed dataset  
df = pd.read_csv("processed_tweets.csv")  

# **Remove NaN values from cleaned_tweet column**  
df = df.dropna(subset=["cleaned_tweet"])  

# Label sentiment  
df["label"] = df["sentiment"].apply(lambda x: 1 if x > 0 else 0)  # Positive = 1, Negative = 0  

# Split data  
X_train, X_test, y_train, y_test = train_test_split(df["cleaned_tweet"], df["label"], test_size=0.2, random_state=42)  

# Convert text to numerical features using TF-IDF  
vectorizer = TfidfVectorizer()  
X_train_vec = vectorizer.fit_transform(X_train)  
X_test_vec = vectorizer.transform(X_test)  

# Train KNN  
knn = KNeighborsClassifier(n_neighbors=5)  
knn.fit(X_train_vec, y_train)  
knn_pred = knn.predict(X_test_vec)  
knn_acc = accuracy_score(y_test, knn_pred)  

# Train Logistic Regression  
logreg = LogisticRegression()  
logreg.fit(X_train_vec, y_train)  
logreg_pred = logreg.predict(X_test_vec)  
logreg_acc = accuracy_score(y_test, logreg_pred)  

# Print accuracy results  
print(f"KNN Accuracy: {knn_acc:.2f}")  
print(f"Logistic Regression Accuracy: {logreg_acc:.2f}")  
