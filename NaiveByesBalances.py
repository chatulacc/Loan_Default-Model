#!/usr/bin/env python
# coding: utf-8

# In[3]:


# ===============================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns


# In[4]:


# 1️ Load Data
file_path = "Loan_default (1).csv"
df = pd.read_csv(file_path)


# In[5]:


print("Original Data Shape:", df.shape)


# In[6]:


# 🔹 Remove LoanID (identifier column, not useful for prediction)
if 'LoanID' in df.columns:
    df.drop(columns=['LoanID'], inplace=True)
    print("✅ LoanID column removed.")


# In[7]:


# 2️ Check Missing Values
print("\nMissing Values per Column:")
print(df.isnull().sum())

# Plot missing values
plt.figure(figsize=(10,5))
sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
plt.title("Missing Values Heatmap")
plt.show()


# In[8]:


# 3️ Handle Missing Values
numeric_features = ['Age', 'Income', 'LoanAmount', 'CreditScore',
                    'MonthsEmployed', 'NumCreditLines', 'InterestRate',
                    'LoanTerm', 'DTIRatio']
categorical_features = ['Education', 'EmploymentType', 'MaritalStatus',
                        'HasMortgage', 'HasDependents', 'LoanPurpose', 'HasCoSigner']
target = 'Default'

for col in numeric_features:
    df[col] = df[col].fillna(df[col].median())
for col in categorical_features:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\n✅ Missing values handled.")
print(df.isnull().sum())


# In[13]:


# Outlier Detection (Before Removal)
plt.figure(figsize=(12,6))
df[numeric_features].boxplot(rot=45)
plt.title("Boxplot of Numeric Features (Before Outlier Removal)")
plt.show()


# In[14]:


#  Outlier Removal (IQR Method)
for col in numeric_features:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
    df = df[(df[col] >= lower) & (df[col] <= upper)]

print("Data Shape after Outlier Removal:", df.shape)


# In[15]:


# Check Boxplots again (After Removal)
plt.figure(figsize=(12,6))
df[numeric_features].boxplot(rot=45)
plt.title("Boxplot of Numeric Features (After Outlier Removal)")
plt.show()


# In[16]:


#  Encode Categorical Features
le_dict = {}
for col in categorical_features:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

print("\n✅ Categorical features encoded.")


# In[17]:


print("\nClass distribution before balancing:")
print(df[target].value_counts())

plt.figure(figsize=(5,4))
sns.countplot(x=target, data=df, palette="Set2")
plt.title("Class Distribution (Before SMOTE)")
plt.show()


# In[18]:


#  Apply SMOTE (oversampling minority class)
X = df[numeric_features + categorical_features]
y = df[target]

smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

print("\nClass distribution after SMOTE:")
print(y_res.value_counts())

plt.figure(figsize=(5,4))
sns.countplot(x=y_res, palette="Set1")
plt.title("Class Distribution (After SMOTE)")
plt.show()

print("\n✅ Preprocessing completed with proof steps.")


# In[19]:


# Save Preprocessed Data to Excel (with both IDs)
df.to_excel("NaiveBayesPreProcessed.xlsx", index=False)
print("\n✅ Preprocessed data saved as preprocessed_loan_data.xlsx")


# In[22]:


# ===============================
# Model Creation (Naive Bayes)
# ===============================

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve

# Use the balanced dataset from SMOTE
X = X_res
y = y_res

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Initialize and train Naive Bayes model
model = GaussianNB()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

# Evaluation Metrics
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_prob))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues")
plt.title("Confusion Matrix")
plt.show()

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.figure(figsize=(6,4))
plt.plot(fpr, tpr, label="Naive Bayes")
plt.plot([0,1], [0,1], linestyle="--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()


# In[31]:


import joblib

# ===============================
# Save Model and Label Encoders
# ===============================

# Save the trained Naive Bayes model
joblib.dump(model, "naive_bayes_model.pkl")

# Save the label encoders dictionary
joblib.dump(le_dict, "label_encoders.pkl")

print("✅ Model and label encoders saved successfully!")


# In[ ]:




