"""
make_heart_cleveland.py -- builds heart_cleveland.csv for imbalanced_v12_inner_cv.py.

Input : processed.cleveland.data from the UCI Heart Disease archive
        (https://archive.ics.uci.edu/dataset/45/heart+disease), 303 rows, '?' = missing.
Output: heart_cleveland.csv, 297 rows -- the 6 rows with a missing 'ca' or 'thal' are removed,
        target = 1 if num > 0 (disease present) else 0 -> 160 no disease / 137 disease.
Expected MD5 of the output: 27d1212464d3494a17b4eb40583b499b

Usage: python make_heart_cleveland.py [path/to/processed.cleveland.data]
"""
import sys
import pandas as pd

COLS = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang',
        'oldpeak', 'slope', 'ca', 'thal', 'num']
CATEGORICAL = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']

src = sys.argv[1] if len(sys.argv) > 1 else 'processed.cleveland.data'
df = pd.read_csv(src, header=None, names=COLS, na_values='?')
n_missing = int(df.isna().any(axis=1).sum())
df = df.dropna().copy()
df['target'] = (df['num'] > 0).astype(int)
df = df.drop(columns='num')
for c in CATEGORICAL:
    df[c] = df[c].astype(int)
df.to_csv('heart_cleveland.csv', index=False)
print(f"removed {n_missing} rows with missing values -> {len(df)} rows; "
      f"class counts {df['target'].value_counts().sort_index().to_dict()}")
