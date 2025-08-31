import re  
import pandas as pd  
import nltk  
from nltk.corpus import stopwords  
from textblob import TextBlob  

nltk.download("stopwords")  
stop_words = set(stopwords.words("english"))  

df = pd.read_csv("covid19_tweets.csv")  
 
df = df.sample(n=200, random_state=42)  

def clean_tweet(tweet):  
    tweet = re.sub(r"http\S+", "", str(tweet))  
    tweet = re.sub(r"@\w+", "", tweet)  
    tweet = re.sub(r"#\w+", "", tweet) 
    tweet = re.sub(r"[^a-zA-Z\s]", "", tweet) 
    tweet = " ".join([word for word in tweet.split() if word.lower() not in stop_words]) 
    return tweet  

df["cleaned_tweet"] = df["text"].apply(clean_tweet)  
 
def get_sentiment(text):  
    return TextBlob(text).sentiment.polarity  

df["sentiment"] = df["cleaned_tweet"].apply(get_sentiment)  

# Save processed dataset  
df.to_csv("processed_tweets.csv", index=False)  
print("✅ Preprocessing & Sentiment Analysis Done! Data saved as 'processed_tweets.csv'")  
