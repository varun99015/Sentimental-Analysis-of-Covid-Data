import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import time
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import nltk

from deeps import label_sentiment, train_and_evaluate

# --- Enhanced Data Preprocessing for COVID Data ---
def load_and_preprocess_covid_data(filepath):
    df = pd.read_csv(filepath)
    
    # COVID-specific cleaning
    df['cleaned_text'] = df['text'].apply(lambda x: re.sub(
        r'\b(covid|corona|virus|pandemic|lockdown)\b', 
        '', str(x), flags=re.IGNORECASE))  # Remove COVID keywords to avoid bias
    
    # Standard preprocessing
    df['cleaned_text'] = df['cleaned_text'].apply(lambda x: re.sub(r'http\S+', '', str(x)))
    df['cleaned_text'] = df['cleaned_text'].apply(lambda x: re.sub(r'[^\w\s]', '', str(x)))
    df['cleaned_text'] = df['cleaned_text'].str.lower()
    
    # Enhanced stopwords
    stop_words = set(stopwords.words('english')).union({
        'covid', 'coronavirus', 'pandemic', 'vaccine', 'mask'
    })
    df['cleaned_text'] = df['cleaned_text'].apply(
        lambda x: ' '.join([word for word in str(x).split() if word not in stop_words]))
    
    # Stemming
    stemmer = PorterStemmer()
    df['cleaned_text'] = df['cleaned_text'].apply(
        lambda x: ' '.join([stemmer.stem(word) for word in str(x).split()]))
    
    return df

# --- Optimized Feature Extraction ---
def extract_features_optimized(df, label_type='textblob'):
    y = df[f'{label_type}_label'].map({'positive': 1, 'negative': 0})
    
    # Pipeline: TF-IDF + Dimensionality Reduction
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
    svd = TruncatedSVD(n_components=300)  # Reduce to 300 latent features
    scaler = StandardScaler()
    
    X = vectorizer.fit_transform(df['cleaned_text'])
    X = svd.fit_transform(X)
    X = scaler.fit_transform(X)
    
    return X, y, (vectorizer, svd, scaler)

# --- Enhanced Models ---
# In your get_enhanced_models() function:
def plot_performance_metrics_improved(results_df):
    import matplotlib.pyplot as plt
    import seaborn as sns

    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Performance Metrics Comparison (Enhanced Models)', fontsize=16)
    sns.set_style("whitegrid")
    palette = sns.color_palette("Set2")

    for i, metric in enumerate(metrics):
        ax = axes[i//2, i%2]
        
        # Sort values for clearer visual comparison
        sorted_df = results_df.sort_values(by=metric, ascending=False)
        
        # Barplot with model-labeling combination for better x-axis clarity
        sorted_df['model_label'] = sorted_df['model'] + ' - ' + sorted_df['labeling'].str.capitalize()
        
        sns.barplot(
            x='model_label',
            y=metric,
            data=sorted_df,
            ax=ax,
            palette=palette
        )

        # Value labels on bars
        for p in ax.patches:
            height = p.get_height()
            ax.annotate(f'{height:.2f}', 
                        (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='bottom', 
                        fontsize=9, color='black', 
                        xytext=(0, 5), textcoords='offset points')

        ax.set_title(metric.capitalize(), fontsize=14)
        ax.set_ylabel(metric.capitalize())
        ax.set_xlabel("")
        ax.set_ylim(0, 1)
        ax.tick_params(axis='x', rotation=45)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig('performance_metrics_comparison_enhanced.png', dpi=300)
    plt.show()

def get_enhanced_models():
    return {
        # Option 1: Ball Tree with Euclidean (faster for medium dimensions)
        'KNN-BallTree': make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(
                n_neighbors=15,
                algorithm='ball_tree',
                metric='minkowski',
                p=2)),
        
        # Option 2: Brute-force with cosine (better for text but slower)
        'KNN-Cosine': make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(
                n_neighbors=15,
                algorithm='brute',
                metric='cosine')),
                
        'LogReg-Optimized': make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                solver='saga',
                penalty='elasticnet',
                l1_ratio=0.5))
    }
# --- Time Complexity Analysis with More Granular Sizes ---
def enhanced_time_analysis(X, y, models):
    sizes = np.linspace(100, len(y), 5, dtype=int)  # 5 evenly spaced sizes
    results = []
    
    for size in sizes:
        X_subset, y_subset = X[:size], y[:size]
        
        for name, model in models.items():
            # Training time
            start = time.time()
            model.fit(X_subset, y_subset)
            train_time = time.time() - start
            
            # Prediction time (average over 10 runs)
            predict_time = np.mean([time.time() - start for _ in range(10)])
            
            results.append({
                'model': name,
                'dataset_size': size,
                'train_time': train_time,
                'predict_time': predict_time
            })
    
    return pd.DataFrame(results)

# --- Advanced Visualization ---
def plot_enhanced_time_complexity(time_df):
    plt.figure(figsize=(14, 6))
    sns.set_style("whitegrid")
    palette = sns.color_palette("husl", 2)
    
    # Training Time
    plt.subplot(1, 2, 1)
    sns.lineplot(
        data=time_df,
        x='dataset_size',
        y='train_time',
        hue='model',
        style='model',
        markers=True,
        dashes=False,
        palette=palette,
        linewidth=2.5
    )
    plt.title("Training Time Complexity (Log Scale)")
    plt.yscale('log')
    plt.xlabel("Dataset Size")
    plt.ylabel("Time (seconds, log scale)")
    
    # Prediction Time
    plt.subplot(1, 2, 2)
    sns.lineplot(
        data=time_df,
        x='dataset_size',
        y='predict_time',
        hue='model',
        style='model',
        markers=True,
        dashes=False,
        palette=palette,
        linewidth=2.5
    )
    plt.title("Prediction Time Complexity")
    plt.xlabel("Dataset Size")
    plt.ylabel("Time (seconds)")
    
    plt.tight_layout()
    plt.savefig('covid_time_complexity.png', dpi=300)
    plt.show()

# --- Main Execution ---
if __name__ == "__main__":
    # Load COVID data
    try:
        df = load_and_preprocess_covid_data('processed_tweets.csv')  # Replace with your COVID dataset
    except FileNotFoundError:
        print("Error: COVID data file not found!")
        exit()
    
    # Label sentiment
    df = label_sentiment(df)
    
    # Initialize enhanced models
    models = get_enhanced_models()
    
    # Results storage
    all_results = []
    
    # Train and evaluate
    for label_type in ['textblob', 'vader']:
        X, y, _ = extract_features_optimized(df, label_type)
        
        for name, model in models.items():
            print(f"\nTraining {name} with {label_type} labels...")
            result = train_and_evaluate(X, y, model, name, label_type)
            all_results.append(result)
    
    # Time complexity analysis
    X, y, _ = extract_features_optimized(df, 'textblob')
    time_df = enhanced_time_analysis(X, y, models)
    results_df = pd.DataFrame(all_results)
    # Generate visualizations
    plot_performance_metrics_improved(results_df)
    plot_enhanced_time_complexity(time_df)
    
    
    # Save results
    pd.DataFrame(all_results).to_csv('improv_results.csv', index=False)
    print("\nCOVID-19 sentiment analysis complete!")