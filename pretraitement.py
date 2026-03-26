"""# **PART 1 — Introduction to the Dataset**"""

# Imports for Anaconda/Jupyter (packages in requirements.txt)

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load local dataset (Anaconda)
df = pd.read_csv("data/train.csv")
# Display the first 5 rows
df.head()

# Identify data types
df.dtypes

import os
os.makedirs("outputs/figures", exist_ok=True)

# Separate numerical / categorical columns
num_cols = df.select_dtypes(include=["number"]).columns.tolist()
cat_cols = df.select_dtypes(exclude=["number"]).columns.tolist()

print("Numériques:", num_cols)
print("Catégorielles:", cat_cols)

# Check for missing values
df.isnull().sum().sort_values(ascending=False)

"""# **PART 2 — Data Cleaning**"""

missing_counts = df.isnull().sum().sort_values(ascending=False)
missing_counts

# List columns with missing values
cols_with_missing = missing_counts[missing_counts > 0].index.tolist()
cols_with_missing

missing_pct = (df.isnull().mean()*100).sort_values(ascending=False).round(2)
missing_pct


# Remove columns with > 40% missing values
# List of columns to drop


to_drop = missing_pct[missing_pct > 40].index.tolist()
to_drop

# The new cleaned dataset
df_clean = df.drop(columns=to_drop)
df_clean.shape

# Verify that the columns were successfully removed
num_cols = df_clean.select_dtypes(include=["number"]).columns.tolist()
cat_cols = df_clean.select_dtypes(exclude=["number"]).columns.tolist()

print("Numériques:", num_cols)
print("Catégorielles:", cat_cols)

# Impute missing values (numerical = median)
from sklearn.impute import SimpleImputer

df_imputed = df_clean.copy()

num_imputer = SimpleImputer(strategy="median")
df_imputed[num_cols] = num_imputer.fit_transform(df_imputed[num_cols])

df_imputed.isnull().sum().sort_values(ascending=False)

# Impute missing values (categorical = mode)
cat_imputer = SimpleImputer(strategy="most_frequent")
df_imputed[cat_cols] = cat_imputer.fit_transform(df_imputed[cat_cols])

df_imputed.isnull().sum().sort_values(ascending=False)

# Select numerical variables to analyze
candidate_outliers = [c for c in ["Age", "Fare", "SibSp", "Parch"] if c in df_imputed.columns]
candidate_outliers

# Define columns to process + choose method
replace_cols = [c for c in ["Age", "Fare"] if c in df_imputed.columns]   # remplacer
remove_cols  = [c for c in ["SibSp", "Parch"] if c in df_imputed.columns] # supprimer lignes

replace_cols, remove_cols

# Boxplots before (detection)
# seaborn and matplotlib already imported

for col in replace_cols + remove_cols:
    plt.figure(figsize=(6,3))
    sns.boxplot(x=df_imputed[col])
    plt.title(f"Boxplot - {col} (avant)")
    plt.show()

# IQR function
import pandas as pd
def iqr_bounds(s: pd.Series):
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return lower, upper

# Replace outliers with the median (Age, Fare)
df_step = df_imputed.copy()

for col in replace_cols:
    lower, upper = iqr_bounds(df_step[col])
    med = df_step[col].median()
    df_step[col] = df_step[col].where(df_step[col].between(lower, upper), med)

df_step[replace_cols].describe()

# Remove rows containing outliers (SibSp, Parch)
df_out = df_step.copy()

mask = pd.Series(True, index=df_out.index)
for col in remove_cols:
    lower, upper = iqr_bounds(df_out[col])
    mask &= df_out[col].between(lower, upper)

before = df_out.shape[0]
df_out = df_out[mask].copy()
after = df_out.shape[0]

print("Lignes avant:", before)
print("Lignes après :", after)
print("Lignes supprimées:", before - after)

# Boxplots after (verification)
for col in replace_cols + remove_cols:
    plt.figure(figsize=(6,3))
    sns.boxplot(x=df_out[col])
    plt.title(f"Boxplot - {col} (après)")
    plt.show()

"""# **Part 3: Data Transformation**"""

# Identify categorical columns
cat_cols = df_out.select_dtypes(exclude=["number"]).columns.tolist()
cat_cols

# One-hot encoding (nominales: Sex, Embarked)
df_encoded = pd.get_dummies(df_out, columns=["Sex", "Embarked"], drop_first=False)
df_encoded.head()

# Choice of the "Pclass" column
col_classe = "Pclass"
df_out[col_classe].head()

# Ordinal encoding as 1/2/3
df_encoded = df_out.copy()

mapping = {
    "1ère classe": 1, "1ere classe": 1, "1st class": 1, "First": 1, "1": 1, 1: 1,
    "2ème classe": 2, "2eme classe": 2, "2nd class": 2, "Second": 2, "2": 2, 2: 2,
    "3ème classe": 3, "3eme classe": 3, "3rd class": 3, "Third": 3, "3": 3, 3: 3
}

df_encoded[col_classe] = df_encoded[col_classe].map(mapping)

df_encoded[col_classe].head()

# Normalization: Identify numerical columns to transform
target = "Survived"

num_cols = df_encoded.select_dtypes(include=["number"]).columns.tolist()
scale_cols = [c for c in num_cols if c != target]

scale_cols

# Normalization (Min-Max scaling) to [0, 1]
from sklearn.preprocessing import MinMaxScaler

df_minmax = df_encoded.copy()

mm = MinMaxScaler()
df_minmax[scale_cols] = mm.fit_transform(df_minmax[scale_cols])

df_minmax[scale_cols].describe().loc[["min", "max"]]

# Standardization (Z-score) with mean 0 and standard deviation 1
from sklearn.preprocessing import StandardScaler

df_standard = df_encoded.copy()

ss = StandardScaler()
df_standard[scale_cols] = ss.fit_transform(df_standard[scale_cols])

df_standard[scale_cols].describe().loc[["mean", "std"]]

# Compare distributions (histograms) before/after
# seaborn and matplotlib already imported

compare_cols = [c for c in ["Age", "Fare"] if c in df_encoded.columns]

for col in compare_cols:
    plt.figure(figsize=(12,3))

    plt.subplot(1,3,1)
    sns.histplot(df_encoded[col], kde=True, bins=30)
    plt.title(f"{col} - Avant")

    plt.subplot(1,3,2)
    sns.histplot(df_minmax[col], kde=True, bins=30)
    plt.title(f"{col} - MinMax [0,1]")

    plt.subplot(1,3,3)
    sns.histplot(df_standard[col], kde=True, bins=30)
    plt.title(f"{col} - Standard (Z-score)")

    plt.show()

"""# **Part 4: Handling Imbalanced Data**"""

# Identify class imbalance

target = "Survived"
df_standard[target].value_counts()


# Handling class imbalance:
# Split into X and Y


X = df_standard.drop(columns=[target])
y = df_standard[target]

X.shape, y.shape

#Undersampling
from imblearn.under_sampling import RandomUnderSampler

rus = RandomUnderSampler(random_state=42)
X_under, y_under = rus.fit_resample(X, y)

y.value_counts(), y_under.value_counts()

#Oversampling with SMOTE
from imblearn.over_sampling import SMOTE

# 1) Check if X contains any non-numeric columns
non_numeric = X.select_dtypes(exclude=["number"]).columns.tolist()
print("Colonnes non numériques dans X:", non_numeric)

# 2) If yes, encode them (one-hot) so that SMOTE can work
X_smote_input = X.copy()
if len(non_numeric) > 0:
    X_smote_input = pd.get_dummies(X_smote_input, columns=non_numeric, drop_first=False)

# 3) Apply SMOTE (if k_neighbors error occurs, set k_neighbors=3)
try:
    smote = SMOTE(random_state=42)
    X_smote, y_smote = smote.fit_resample(X_smote_input, y)
except ValueError as e:
    print("Erreur SMOTE:", e)
    print("On réessaie avec k_neighbors=3 ...")
    smote = SMOTE(random_state=42, k_neighbors=3)
    X_smote, y_smote = smote.fit_resample(X_smote_input, y)

# 4) Result
y.value_counts(), y_smote.value_counts()