import pandas as pd

# Replace with your CSV path
df = pd.read_csv("loan_default.csv")

# Check first rows
print(df.head())

# Check dataset shape and info
print("Dataset shape:", df.shape)
print(df.info())



