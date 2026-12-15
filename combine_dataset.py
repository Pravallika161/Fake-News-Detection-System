
import pandas as pd

# Load datasets
fake = pd.read_csv("dataset/Fake.csv")
real = pd.read_csv("dataset/True.csv")

# Assign labels
fake["label"] = 0
real["label"] = 1

# Combine both datasets
data = pd.concat([fake, real], axis=0)

# Shuffle the dataset
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# Display first five records
print("Combined Dataset:")
print(data.head())

# Display dataset information
print("\nDataset Shape:")
print(data.shape)

# Display label distribution
print("\nLabel Distribution:")
print(data["label"].value_counts())

# Save combined dataset
data.to_csv("dataset/combined_news.csv", index=False)

print("\nCombined dataset saved successfully!")
