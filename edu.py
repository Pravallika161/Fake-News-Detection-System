
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load combined dataset
data = pd.read_csv("dataset/combined_news.csv")

# Dataset information
print("Dataset Information:")
print(data.info())

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(data.duplicated().sum())

# Label distribution
print("\nNews Distribution:")
print(data["label"].value_counts())

# Plot fake vs real news
plt.figure(figsize=(7, 5))

sns.countplot(
    data=data,
    x="label"
)

plt.title("Fake News vs Real News Distribution")
plt.xlabel("News Label (0 = Fake, 1 = Real)")
plt.ylabel("Number of Articles")

plt.savefig("news_distribution.png")
plt.show()

# Calculate article text length
data["text_length"] = data["text"].fillna("").astype(str).apply(len)

print("\nAverage Article Length:")
print(data.groupby("label")["text_length"].mean())

# Plot article length distribution
plt.figure(figsize=(8, 5))

sns.histplot(
    data=data,
    x="text_length",
    hue="label",
    bins=50
)

plt.title("Article Length Distribution")
plt.xlabel("Article Length")
plt.ylabel("Frequency")

plt.savefig("article_length.png")
plt.show()

print("\nEDA Completed Successfully!")
