
import re
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Load trained model and TF-IDF vectorizer
model = joblib.load("fake_news_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# Initialize text preprocessing tools
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

# Text cleaning function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    words = text.split()
    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# Predict news
print("================================")
print("       FAKE NEWS DETECTOR")
print("================================")

news = input("\nEnter news article: ")

cleaned_news = clean_text(news)

news_vector = tfidf.transform([cleaned_news])

prediction = model.predict(news_vector)[0]
probability = model.predict_proba(news_vector)[0]

print("\nPrediction Result:")
if prediction == 0:
    print("FAKE NEWS")
else:
    print("REAL NEWS")

print("\nPrediction Confidence:",
      round(max(probability) * 100, 2), "%")
