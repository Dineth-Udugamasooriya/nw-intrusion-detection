import argparse, json
import numpy as np, pandas as pd, joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

# Columns that should be excluded from the model training by default (can be overridden with --keep_cols)
'''
uid is an identifier, not a meaningful network behaviour feature.
src_ip and dst_ip could allow the model to memorise specific network endpoints.
attack_type might reveal the attack subtype directly.
attack_category is the target label itself.
traffic_type might be another representation of the target label.
'''
DEFAULT_DROP = ["src_ip", "dst_ip", "uid", "timestamp", "ue_id", "rnti", "cellid",
                "traffic_type", "attack_type", "attack_category", "_source_file", "frame.time"]

p = argparse.ArgumentParser()
p.add_argument("--file", required=True)
p.add_argument("--label_col", default="attack_category")
p.add_argument("--benign_label", default="benign")
p.add_argument("--attack_labels", nargs="*", default=["dos", "probe", "bruteforce"])
p.add_argument("--max_per_class", type=int, default=100000)
p.add_argument("--block_col", default="attack_type")
p.add_argument("--drop_cols", nargs="*", default=DEFAULT_DROP)
p.add_argument("--keep_cols", nargs="*", default=[], help="override: never drop these")
a = p.parse_args()

'''
Pre-processing
'''

'''1. Load '''
df = pd.read_csv(a.file, low_memory=False, na_values=["-", "(empty)", ""])
df.columns = [c.strip() for c in df.columns] # to remove whitespaces
print("Loaded", a.file, df.shape)

df = df.dropna(subset=[a.label_col]) # drop rows without a label (label = attack_category)
print("Labelled rows:", len(df))
print("\nFull class distribution:\n", df[a.label_col].value_counts().to_string()) # distribution of the target classes (to identify class imbalance)

# if "attack_type" in df:
#     print("\nattack_type by category:\n", df.groupby([a.label_col, "attack_type"]).size().to_string())

'''2. Select classes (Retain classes of interest: benign + attack_labels)'''
keep = [a.benign_label] + list(a.attack_labels)
df = df[df[a.label_col].isin(keep)].copy()

# 3. Clean 
df = df.replace([np.inf, -np.inf], np.nan) # replace infinity values with NaN
df = df.dropna(axis=1, how="all") # drop columns that are all NaN

#try to convert non-numeric cilumns to numeric if possible (if 90% of the values can be converted to numeric)
print("\nConverting non-numeric columns to numeric where possible...")
for c in df.columns:
    if df[c].dtype == object and c not in (a.label_col, a.block_col):
        conv = pd.to_numeric(df[c], errors="coerce")
        if conv.notna().sum() >= 0.9 * df[c].notna().sum() and df[c].notna().any():
            df[c] = conv
            print(f"Converted column {c} to numeric")

drop = (set(a.drop_cols) | {a.label_col}) - set(a.keep_cols) # columns to drop (union of default drop columns and label column, minus any columns explicitly kept)
feat_cols = [c for c in df.columns if c not in drop]

dedup_cols = feat_cols + [a.label_col]

if a.block_col in df.columns and a.block_col not in feat_cols:
    dedup_cols.append(a.block_col)

before = df[a.label_col].value_counts()
df = df.drop_duplicates(subset=dedup_cols)   # duplicates judged on model features, not on unique ids
after = df[a.label_col].value_counts()

# To identify how many columns were removed from eadch class due to duplicate feature vectors
print("\nDuplicate feature-vectors removed (before -> after):")
for k in before.index:
    print(f"  {k}: {before[k]} -> {after.get(k, 0)}")

'''4. Cap per class (Limiting the number of samples per class)'''
parts = [] # This list will hold the capped DataFrames for each class

for lbl, g in df.groupby(a.label_col, sort=False):
    if len(g) > a.max_per_class:
        g = g.iloc[np.linspace(0, len(g) - 1, a.max_per_class).astype(int)] # selects evenly spaced indices from the group to limit the number of samples per class (for reproducibility and to avoid bias towards any particular part of the dataset)
        # g is a DataFrame containing the capped samples for the current label (lbl)
    parts.append(g)

# print("parts list:", parts)

df = pd.concat(parts).sort_index().reset_index(drop=True) # Concatenate the capped groups back into a single DataFrame, sort by index, and reset the index (restore original order of rows in the dataset)

y = df[a.label_col].astype(str) #astype
print("After cap:\n", y.value_counts().to_string())
