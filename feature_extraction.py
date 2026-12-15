
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz

# Load preprocessed dataset
data = pd.read_csv("dataset/preprocessed_news.csv")

# Remove duplicate records
data = data.drop_duplicates()

print("Dataset loaded successfully!")
print("Total records after removing duplicates:", len(data))

# Separate text and labels
X = data["clean_text"].fillna("")
y = data["label"]

# Initialize TF-IDF Vectorizer
tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

# Convert text into numerical features
print("\nExtracting TF-IDF features...")

X_tfidf = tfidf.fit_transform(X)

# Save TF-IDF features
save_npz("dataset/X_features.npz", X_tfidf)

# Save labels
y.to_csv("dataset/y_labels.csv", index=False)

# Save vectorizer
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("\nTF-IDF Feature Extraction Completed!")
print("Feature matrix shape:", X_tfidf.shape)
print("Number of features:", len(tfidf.get_feature_names_out()))
