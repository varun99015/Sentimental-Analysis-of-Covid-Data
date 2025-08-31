import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import time


df = pd.read_csv('processed_tweets.csv')
if 'cleaned_tweet' not in df.columns or 'sentiment' not in df.columns:
    raise ValueError("Dataset must contain 'cleaned_tweet' and 'sentiment' columns.")

df = df.dropna(subset=['cleaned_tweet'])

df['label'] = df['sentiment'].apply(lambda x: 1 if x >= 0.05 else 0) 
vectorizer = TfidfVectorizer(stop_words='english', max_features=50)
X = vectorizer.fit_transform(df['cleaned_tweet']).toarray()

X_train, X_test, y_train, y_test = train_test_split(X, df['label'], test_size=0.2, random_state=42)

def evaluate_model(model, X_train, y_train, X_test, y_test):
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    y_pred = model.predict(X_test)
    return {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'time': train_time
    }
knn = KNeighborsClassifier(n_neighbors=3)
lr = LogisticRegression()
results_knn = evaluate_model(knn, X_train, y_train, X_test, y_test)
results_lr = evaluate_model(lr, X_train, y_train, X_test, y_test)

print("KNN Results:", results_knn)
print("Logistic Regression Results:", results_lr)