import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv('Loan_default.csv')

# Preview data
print("Shape of dataset:", df.shape)
print(df.head())


# Check column types and non-null counts
print(df.info())

# Check for missing values
print("\nMissing values per column:\n", df.isnull().sum())



# Drop LoanID
df = df.drop('LoanID', axis=1)

print("Shape after dropping LoanID:", df.shape)


from sklearn.preprocessing import StandardScaler

# Initialize scaler
scaler = StandardScaler()

# Fit and transform only the features (not target)
X_scaled = scaler.fit_transform(X_encoded)

print("Scaled feature matrix shape:", X_scaled.shape)


import pandas as pd

# Make a copy of the dataframe to avoid modifying original
df_work = df.copy()

# One-Hot Encode categorical columns
categorical_cols = ['Education', 'EmploymentType', 'MaritalStatus', 
                    'HasMortgage', 'HasDependents', 'LoanPurpose', 'HasCoSigner']
df_work = pd.get_dummies(df_work, columns=categorical_cols, drop_first=True)

# Convert boolean columns to 0/1
bool_cols = df_work.select_dtypes(include='bool').columns
df_work[bool_cols] = df_work[bool_cols].astype(int)

# Separate features and target
X_encoded = df_work.drop('Default', axis=1)
y = df_work['Default']

print("Shape after encoding:", X_encoded.shape)
print(X_encoded.head())


from sklearn.preprocessing import StandardScaler

# Initialize scaler
scaler = StandardScaler()

# Fit and transform only the features (not target)
X_scaled = scaler.fit_transform(X_encoded)

print("Scaled feature matrix shape:", X_scaled.shape)


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)


# Save DataFrame to CSV
X_encoded.to_csv("preprocessed_data(new).csv", index=False)


# Check the target distribution
print(df['Default'].value_counts())
print(df['Default'].value_counts(normalize=True))

pip install imbalanced-learn



import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE

print("Before SMOTE:")
print(y_train.value_counts())

smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

print("After SMOTE:")
print(pd.Series(y_train_sm).value_counts())

model = LogisticRegression(max_iter=1000)
model.fit(X_train_sm, y_train_sm)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

import pickle

# Save model
with open("loan_default_model.pkl", "wb") as f:
    pickle.dump(model, f)

# Save scaler
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Model and Scaler saved successfully!")


import matplotlib.pyplot as plt

# Create feature importance dataframe again
feature_names = X_encoded.columns
coefficients = model.coef_[0]

feature_importance = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': coefficients,
    'Importance (Abs)': np.abs(coefficients)
})

# Sort by absolute importance
feature_importance = feature_importance.sort_values(by='Importance (Abs)', ascending=False)

# Plot top 15 important features
plt.figure(figsize=(10,6))
plt.barh(feature_importance['Feature'].head(15),
         feature_importance['Coefficient'].head(15),
         color=['red' if c > 0 else 'blue' for c in feature_importance['Coefficient'].head(15)])
plt.xlabel("Coefficient Value")
plt.title("Top 15 Feature Importances (Logistic Regression)")
plt.gca().invert_yaxis()  # most important at the top
plt.show()


from nbformat import read

with open("Loan_Defauld_Pre(new).ipynb") as f:
    nb = read(f, as_version=4)

code_cells = [cell['source'] for cell in nb.cells if cell.cell_type == 'code']

with open("all_code.py", "w") as f:
    f.write("\n\n".join(code_cells))


