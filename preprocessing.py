
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download stopwords
nltk.download("stopwords")

# Load dataset
data = pd.read_csv("dataset/combined_news.csv")

# Initialize stopwords and stemmer
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

# Text cleaning function
def clean_text(text):
    text = str(text).lower()
    
    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)
    
    # Remove special characters and numbers
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    
    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()
    
    # Remove stopwords and apply stemming
    words = text.split()
    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]
    
    return " ".join(words)

# Apply text cleaning
print("Cleaning news articles...")

data["clean_text"] = (
    data["title"].fillna("") + " " + data["text"].fillna("")
).apply(clean_text)

# Save preprocessed dataset
data.to_csv("dataset/preprocessed_news.csv", index=False)

print("\nPreprocessing Completed Successfully!")
print("Total records:", len(data))
print("\nSample cleaned news:")
print(data["clean_text"].iloc[0][:500])

