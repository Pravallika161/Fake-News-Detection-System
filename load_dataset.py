
import pandas as pd

# Load fake news dataset
fake = pd.read_csv("dataset/Fake.csv")

# Load real news dataset
real = pd.read_csv("dataset/True.csv")

# Display dataset information
print("Fake News Dataset:")
print(fake.head())

print("\nReal News Dataset:")
print(real.head())

# Check dataset shapes
print("\nFake Dataset Shape:", fake.shape)
print("Real Dataset Shape:", real.shape)

# Check missing values
print("\nFake Dataset Missing Values:")
print(fake.isnull().sum())

print("\nReal Dataset Missing Values:")
print(real.isnull().sum())
