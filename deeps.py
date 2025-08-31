import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import time
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import nltk
nltk.download('stopwords')


def load_and_preprocess_data(filepath):
    # Load CSV file
    df = pd.read_csv(filepath)
    
    # Basic preprocessing
    df['cleaned_text'] = df['text'].apply(lambda x: re.sub(r'http\S+|www\S+|https\S+', '', str(x), flags=re.MULTILINE))  # Remove URLs
    df['cleaned_text'] = df['cleaned_text'].apply(lambda x: re.sub(r'\@\w+|\#', '', str(x)))  # Remove mentions and hashtags
    df['cleaned_text'] = df['cleaned_text'].apply(lambda x: re.sub(r'[^\w\s]', '', str(x)))  # Remove punctuation
    df['cleaned_text'] = df['cleaned_text'].str.lower()  # Convert to lowercase
    
    # Tokenization and stopword removal
    stop_words = set(stopwords.words('english'))
    df['cleaned_text'] = df['cleaned_text'].apply(lambda x: ' '.join([word for word in str(x).split() if word not in stop_words]))
    
    # Stemming
    stemmer = PorterStemmer()
    df['cleaned_text'] = df['cleaned_text'].apply(lambda x: ' '.join([stemmer.stem(word) for word in str(x).split()]))
    
    return df


def label_sentiment(df):
    # TextBlob labeling
    df['textblob_sentiment'] = df['cleaned_text'].apply(lambda x: TextBlob(str(x)).sentiment.polarity)
    df['textblob_label'] = df['textblob_sentiment'].apply(lambda x: 'positive' if x > 0 else 'negative')
    
    # VADER labeling
    analyzer = SentimentIntensityAnalyzer()
    df['vader_sentiment'] = df['cleaned_text'].apply(lambda x: analyzer.polarity_scores(str(x))['compound'])
    df['vader_label'] = df['vader_sentiment'].apply(lambda x: 'positive' if x >= 0.05 else 'negative')
    
    return df

# 3. Feature Extraction
def extract_features(df, label_type='textblob'):
    # Select labels based on specified labeling method
    if label_type == 'textblob':
        y = df['textblob_label'].map({'positive': 1, 'negative': 0})
    else:
        y = df['vader_label'].map({'positive': 1, 'negative': 0})
    
    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df['cleaned_text'])
    
    return X, y, vectorizer

# 4. Model Training and Evaluation
def train_and_evaluate(X, y, model, model_name, label_type):
    # Split data (90:10 ratio as per research)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
    
    # Time measurement
    start_train = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_train
    
    start_predict = time.time()
    y_pred = model.predict(X_test)
    predict_time = time.time() - start_predict
    
    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    precision = report['weighted avg']['precision']
    recall = report['weighted avg']['recall']
    f1 = report['weighted avg']['f1-score']
    
    # ROC Curve and AUC
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:  # For KNN without predict_proba
        y_prob = model.predict(X_test)
    
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    # K-Fold Cross Validation (10 folds)
    kfold = KFold(n_splits=10, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X, y, cv=kfold)
    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)
    
    return {
        'model': model_name,
        'labeling': label_type,
        'train_time': train_time,
        'predict_time': predict_time,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'cv_mean': cv_mean,
        'cv_std': cv_std,
        'fpr': fpr,
        'tpr': tpr
    }

# 5. Time Complexity Analysis
def time_complexity_analysis(X, y, models):
    sizes = [100, 200, len(y)]  # Adjusted sizes for small dataset
    results = []
    
    for size in sizes:
        if size > X.shape[0]:  # Use shape[0] for sparse matrices
            continue
            
        X_subset = X[:size]
        y_subset = y[:size]
        
        for model_name, model in models.items():
            # Create new instance to avoid fitting on partial data
            if model_name == 'KNN':
                current_model = KNeighborsClassifier(n_neighbors=15)
            else:
                current_model = LogisticRegression(max_iter=1000)
            
            start_train = time.time()
            current_model.fit(X_subset, y_subset)
            train_time = time.time() - start_train
            
            start_predict = time.time()
            current_model.predict(X_subset)
            predict_time = time.time() - start_predict
            
            results.append({
                'model': model_name,
                'dataset_size': size,
                'train_time': train_time,
                'predict_time': predict_time
            })
    
    return pd.DataFrame(results)

# 6. Visualization Functions
def plot_performance_metrics(results_df):
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Performance Metrics Comparison')
    
    for i, metric in enumerate(metrics):
        ax = axes[i//2, i%2]
        sns.barplot(x='model', y=metric, hue='labeling', data=results_df, ax=ax)
        ax.set_title(metric.capitalize())
        ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.show()

def plot_roc_curves(results):
    plt.figure(figsize=(10, 8))
    for result in results:
        plt.plot(result['fpr'], result['tpr'], 
                 label=f"{result['model']} ({result['labeling']}) AUC = {result['roc_auc']:.2f}")
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.show()

def plot_time_complexity(time_df):
    plt.figure(figsize=(12, 6))
    
    # Training time
    plt.subplot(1, 2, 1)
    for model in time_df['model'].unique():
        subset = time_df[time_df['model'] == model]
        plt.plot(subset['dataset_size'], subset['train_time'], 'o-', label=model)
    plt.xlabel('Dataset Size')
    plt.ylabel('Training Time (seconds)')
    plt.title('Training Time Complexity')
    plt.legend()
    
    # Prediction time
    plt.subplot(1, 2, 2)
    for model in time_df['model'].unique():
        subset = time_df[time_df['model'] == model]
        plt.plot(subset['dataset_size'], subset['predict_time'], 'o-', label=model)
    plt.xlabel('Dataset Size')
    plt.ylabel('Prediction Time (seconds)')
    plt.title('Prediction Time Complexity')
    plt.legend()
    
    plt.tight_layout()
    plt.show()

# Main Execution
if __name__ == "__main__":
   
    try:
        df = load_and_preprocess_data('processed_tweets.csv')
    except FileNotFoundError:
        print("Error: File not found. Please ensure the CSV file is in the correct path.")
        exit()
    
    
    df = label_sentiment(df)
    
    print("\nSentiment Distribution:")
    print("TextBlob - Positive:", sum(df['textblob_label'] == 'positive'), 
          "Negative:", sum(df['textblob_label'] == 'negative'))
    print("VADER - Positive:", sum(df['vader_label'] == 'positive'), 
          "Negative:", sum(df['vader_label'] == 'negative'))
    
    models = {
        'KNN': KNeighborsClassifier(n_neighbors=15),  # Optimal K from research
        'Logistic Regression': LogisticRegression(max_iter=1000)
    }
    
    # Results storage
    all_results = []
    
    # Train and evaluate with both labeling methods
    for label_type in ['textblob', 'vader']:
        X, y, _ = extract_features(df, label_type)
        
        for model_name, model in models.items():
            print(f"\nTraining {model_name} with {label_type} labeling...")
            result = train_and_evaluate(X, y, model, model_name, label_type)
            all_results.append(result)
            
            # Print results
            print(f"Accuracy: {result['accuracy']:.4f}")
            print(f"Training Time: {result['train_time']:.4f}s")
            print(f"Prediction Time: {result['predict_time']:.4f}s")
            print(f"10-Fold CV Accuracy: {result['cv_mean']:.4f} ± {result['cv_std']:.4f}")
            print(f"AUC: {result['roc_auc']:.4f}")
    
    # Convert results to DataFrame
    results_df = pd.DataFrame(all_results)
    
    # Time complexity analysis
    print("\nRunning time complexity analysis...")
    X, y, _ = extract_features(df, 'textblob')  # Using one labeling method for this
    time_df = time_complexity_analysis(X, y, models)
    
    # Visualizations
    print("\nGenerating visualizations...")
    plot_performance_metrics(results_df)
    plot_roc_curves(all_results)
    plot_time_complexity(time_df)
    
    # Save results
    results_df.to_csv('sentiment_analysis_results.csv', index=False)
    time_df.to_csv('time_complexity_results.csv', index=False)
    print("\nAnalysis complete. Results saved to CSV files.")