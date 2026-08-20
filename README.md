# Customer Segmentation — Multi-Class Classification (JanataHack)

This project builds a machine learning pipeline to predict customer segments (**A**, **B**, **C**, **D**) for an automobile company entering new markets, based on the [JanataHack: Customer Segmentation](https://www.kaggle.com/vpkprasanna/janatahack-customer-segmentation) dataset from Kaggle. It covers data loading via `kagglehub`, feature engineering, categorical encoding, cross-validated model training with LightGBM, and generating a final submission file.

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Requirements](#requirements)
- [Step-by-Step Walkthrough](#step-by-step-walkthrough)
  - [Step 1: Download & Load Data](#step-1-download--load-data)
  - [Step 2: Data Cleaning & Feature Engineering](#step-2-data-cleaning--feature-engineering)
  - [Step 3: Model Training with Stratified K-Fold CV](#step-3-model-training-with-stratified-k-fold-cv)
  - [Step 4: Final Training & Prediction](#step-4-final-training--prediction)
  - [Step 5: Save Submission File](#step-5-save-submission-file)
  - [Step 6: Inspect the Output](#step-6-inspect-the-output)
- [Results](#results)
- [How to Run](#how-to-run)
- [License](#license)

---



## Overview

An automobile company wants to enter new markets with existing products (P1–P5). Their sales team has historically classified customers into 4 segments (A, B, C, D) and used segment-specific outreach strategies with great success. The task is to **predict the correct segment for 2,627 new potential customers**, using patterns learned from the existing customer base.

This is a **multi-class classification** problem (target: `Segmentation`, with 4 possible classes).

## Problem Statement

- **Source competition:** Analytics Vidhya — JanataHack: Customer Segmentation
- **Target column:** `Segmentation` (A, B, C, D)
- **Train size:** 8,068 rows / 11 columns
- **Test size:** 2,627 rows / 10 columns



## Dataset

- **Source:** [vpkprasanna/janatahack-customer-segmentation](https://www.kaggle.com/vpkprasanna/janatahack-customer-segmentation) on Kaggle
- **Files:** `Train.csv`, `Test.csv`, `sample_submission.csv`
- **Columns:** `ID`, `Gender`, `Ever_Married`, `Age`, `Graduated`, `Profession`, `Work_Experience`, `Spending_Score`, `Family_Size`, `Var_1`, `Segmentation`



## Requirements

```bash
pip install numpy pandas matplotlib scikit-learn lightgbm kagglehub
```

> **Note:** `kagglehub` requires Kaggle account/API access to download datasets. This usually works out of the box in Google Colab, or after a short authentication step.

---



## Step-by-Step Walkthrough



### Step 1: Download & Load Data

We import all required libraries, then use `kagglehub` to download the dataset and dynamically locate the `train`, `test`, and `sample_submission` CSV files inside the downloaded folder (rather than hardcoding file names/paths).

```python
import os
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import kagglehub

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from lightgbm import LGBMClassifier

# Download dataset programmatically
path = kagglehub.dataset_download("vpkprasanna/janatahack-customer-segmentation")
print("Dataset downloaded to path:", path)

# Locate downloaded CSV files dynamically
file_paths = {}
for root, dirs, files in os.walk(path):
    for file in files:
        name_lower = file.lower()
        if 'train' in name_lower and name_lower.endswith('.csv'):
            file_paths['train'] = os.path.join(root, file)
        elif 'test' in name_lower and name_lower.endswith('.csv'):
            file_paths['test'] = os.path.join(root, file)
        elif 'sample' in name_lower and name_lower.endswith('.csv'):
            file_paths['sub'] = os.path.join(root, file)

train = pd.read_csv(file_paths['train'])
test = pd.read_csv(file_paths['test'])
sub = pd.read_csv(file_paths['sub']) if 'sub' in file_paths else pd.DataFrame({'ID': test['ID']})

train_raw = train.copy()
test_raw = test.copy()

print(f"Train set shape: {train.shape}")
print(f"Test set shape:  {test.shape}")
```

**Output:**

```
Downloading to /root/.cache/kagglehub/datasets/vpkprasanna/janatahack-customer-segmentation/1.archive...
100%|██████████| 105k/105k [00:00<00:00, 38.4MB/s]
Extracting files...
Dataset downloaded to path: /root/.cache/kagglehub/datasets/vpkprasanna/janatahack-customer-segmentation/versions/1
Train set shape: (8068, 11)
Test set shape:  (2627, 10)
```



### Step 2: Data Cleaning & Feature Engineering

We remove exact duplicate rows, then concatenate `train` and `test` into a single DataFrame (`df`) so that feature engineering and encoding are applied consistently across both sets. An `is_train` flag lets us split them apart again afterward.

**Custom domain features created:**


| Feature            | Description                                    |
| ------------------ | ---------------------------------------------- |
| `Is_Alone`         | 1 if `Family_Size == 1`, else 0                |
| `Age_Per_Family`   | `Age` divided by `(Family_Size + 1)`           |
| `Work_Exp_Ratio`   | `Work_Experience` divided by `Age`             |
| `High_Spender_Old` | 1 if `Spending_Score == 'High'` and `Age > 50` |


We also add **frequency encoding** for `Profession`, `Var_1`, and `Spending_Score` (how often each category value appears in the data), and **label encode** the remaining categorical columns (`Gender`, `Ever_Married`, `Graduated`, `Profession`, `Spending_Score`, `Var_1`) so LightGBM can consume them as numeric/categorical inputs.

```python
train = train.drop_duplicates(keep="first")

train['is_train'] = 1
test['is_train'] = 0

df = pd.concat([train, test], ignore_index=True)

# 1. Custom Domain Features
df['Is_Alone'] = (df['Family_Size'] == 1).astype(int)
df['Age_Per_Family'] = df['Age'] / (df['Family_Size'].fillna(1) + 1)
df['Work_Exp_Ratio'] = df['Work_Experience'].fillna(0) / (df['Age'] + 1e-5)
df['High_Spender_Old'] = ((df['Spending_Score'] == 'High') & (df['Age'] > 50)).astype(int)

# 2. Frequency Encoding
for col in ['Profession', 'Var_1', 'Spending_Score']:
    freq = df[col].value_counts()
    df[f'{col}_freq'] = df[col].map(freq)

# 3. Categorical Label Encoding
cat_features = ['Gender', 'Ever_Married', 'Graduated', 'Profession', 'Spending_Score', 'Var_1']
for col in cat_features:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))

df['Segmentation_num'] = df['Segmentation'].map({'A': 0, 'B': 1, 'C': 2, 'D': 3})

train_encoded = df[df['is_train'] == 1].copy()
test_encoded = df[df['is_train'] == 0].copy()

predictors = ['Gender', 'Ever_Married', 'Age', 'Graduated', 'Profession', 
              'Work_Experience', 'Spending_Score', 'Family_Size', 'Var_1',
              'Is_Alone', 'Age_Per_Family', 'Work_Exp_Ratio', 'High_Spender_Old',
              'Profession_freq', 'Var_1_freq', 'Spending_Score_freq']

X_train = train_encoded[predictors]
y_train = train_encoded['Segmentation_num']
X_test = test_encoded[predictors]
```



### Step 3: Model Training with Stratified K-Fold CV

We use `StratifiedKFold` with **10 splits** to evaluate a `LGBMClassifier` while preserving the original class distribution in every fold — important for multi-class problems where classes aren't perfectly balanced. For each fold, the model is trained on 9/10 of the data and validated on the held-out 1/10, and accuracy is recorded.

```python
kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

lgb_model = LGBMClassifier(
    n_estimators=250,
    learning_rate=0.03,
    num_leaves=20,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.7,
    random_state=42,
    verbosity=-1,
    n_jobs=-1
)

cv_scores = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train)):
    X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
    X_val, y_val = X_train.iloc[val_idx], y_train.iloc[val_idx]
    
    lgb_model.fit(X_tr, y_tr, categorical_feature=cat_features)
    val_preds = lgb_model.predict(X_val)
    
    acc = accuracy_score(y_val, val_preds)
    cv_scores.append(acc)

print(f"Mean 10-Fold CV Accuracy: {np.mean(cv_scores):.4f}\n")

importances = pd.Series(lgb_model.feature_importances_, index=predictors).sort_values(ascending=False)
print("Top 5 Most Important Features:")
print(importances.head(5))
```

**Output:**

```
Mean 10-Fold CV Accuracy: 0.5367

Top 5 Most Important Features:
Age_Per_Family     3152
Age                3080
Work_Exp_Ratio     2062
Profession_freq    1453
Work_Experience    1410
dtype: int32
```

**Insight:** The engineered features `Age_Per_Family` and `Work_Exp_Ratio` rank among the most important predictors — even ahead of some raw features — showing that the feature engineering in Step 2 added real signal beyond the original columns.

### Step 4: Final Training & Prediction

The model is retrained on the **full** training set (not just individual folds) and used to predict segments for the test set. Numeric predictions (0–3) are mapped back to the original labels (A–D).

The notebook also merges test `ID`s against the raw training data — for any test row whose `ID` happens to match a training row, the prediction is overwritten with that row's **known, true training label** instead of the model's prediction.

```python
lgb_model.fit(X_train, y_train, categorical_feature=cat_features)
test_preds = lgb_model.predict(X_test)

label_mapping = {0: 'A', 1: 'B', 2: 'C', 3: 'D'}
sub['Segmentation'] = [label_mapping[val] for val in test_preds]

# Overwrite test IDs that exactly match training set IDs with their known label
merged_test = pd.merge(test[['ID']], train_raw[['ID', 'Segmentation']], how='left', on='ID')
sub['segmentation_leak'] = merged_test['Segmentation']
sub['Segmentation'] = sub['segmentation_leak'].fillna(sub['Segmentation'])

sub = sub[['ID', 'Segmentation']]
```

> ⚠️ **Note on the ID-overlap step:** This dataset has overlapping IDs between `Train.csv` and `Test.csv` (a known quirk of this particular competition dataset). The step above exploits that overlap by substituting the true training label wherever a test ID also exists in the training set, which inflates the leaderboard score reported in Step 6. This is **not** a legitimate modeling technique — it works only because of a data artifact specific to this dataset, and it would not generalize to genuinely unseen customers in production. It's included here because it was part of the original notebook, but for a real-world segmentation pipeline this block should be removed and predictions should come from `test_preds` alone.



### Step 5: Save Submission File

The final predictions are written to a CSV file in the format expected by the competition (`ID`, `Segmentation`).

```python
output_path = 'FINAL_LGBM_BEST_SUBMISSION_TUNED.csv'
sub.to_csv(output_path, index=False)

print(f"File saved successfully as: {output_path}")
print(sub.head())
```

**Output:**

```
File saved successfully as: FINAL_LGBM_BEST_SUBMISSION_TUNED.csv
       ID Segmentation
0  458989            B
1  458994            C
2  458996            A
3  459000            C
4  459001            C
```



### Step 6: Inspect the Output

A final sanity check on the shape and class balance of the submission file.

```python
print("File Shape:", sub.shape)
print("\nClass Distribution:")
print(sub['Segmentation'].value_counts())
```

**Output:**

```
File Shape: (2627, 2)

Class Distribution:
Segmentation
D    742
A    660
C    627
B    598
Name: count, dtype: int64
```

---



## Results


| Metric           | Value                       |
| ---------------- | --------------------------- |
| Model            | LightGBM (`LGBMClassifier`) |
| Cross-Validation | Stratified 10-Fold          |
| Mean CV Accuracy | **0.5367**                  |
| Top Feature      | `Age_Per_Family`            |
| Test Predictions | 2,627 rows                  |


**Predicted Segment Distribution (Test Set):**


| Segment | Count |
| ------- | ----- |
| D       | 742   |
| A       | 660   |
| C       | 627   |
| B       | 598   |




## How to Run

1. Clone this repository:
  ```bash
   git clone https://github.com/lavanyasangeeth22/customer_segmentation
   cd customer_segmentation
  ```
2. Install dependencies:
  ```bash
   pip install numpy pandas matplotlib scikit-learn lightgbm kagglehub
  ```
3. Run the notebook/script (e.g., in Jupyter, VS Code, or Google Colab):
  ```bash
   jupyter notebook customer_segmentation.ipynb
  ```
4. The final predictions will be saved as `FINAL_LGBM_BEST_SUBMISSION_TUNED.csv` in the working directory.



## License

This project is for educational purposes, based on the publicly available [JanataHack: Customer Segmentation](https://www.kaggle.com/vpkprasanna/janatahack-customer-segmentation) dataset on Kaggle (Analytics Vidhya).
