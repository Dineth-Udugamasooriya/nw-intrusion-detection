"""
Part 1: Lightweight intrusion detector for NetsLab-5GORAN-IDD.

Usage:
    python part1_train_detector.py --data_dir ./data --label_col <label column> \
        --benign_label Benign --n_attack 3 --max_per_class 50000

Run once with --inspect to see columns, label distribution and candidate
group/time columns, then set the arguments accordingly.

Design choices (state these as hypotheses/justifications in your report):
- Only benign + the N largest attack classes are kept (documented in meta.json).
- Exact duplicate rows are dropped BEFORE splitting (limits duplicate leakage).
- If a flow/session/time column exists, split by group or by time so that
  related rows never appear in both train and test. Otherwise stratified split
  (document this as a limitation).
- All preprocessing and benign reference statistics are fit on TRAIN only.
- Imbalance: class_weight="balanced" + capped per-class sampling.
- Model: Random Forest (small, fast, gives feature importances/explanations).
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

p = argparse.ArgumentParser()
p.add_argument("--data_dir", default=None)
p.add_argument("--file", default=None, help="single summary CSV, e.g. Network_Dataset.csv (recommended)")
p.add_argument("--attack_labels", nargs="*", default=None,
               help="exact attack label values to keep (default: the N largest)")
p.add_argument("--label_col", default=None)
p.add_argument("--benign_label", default="Benign")
p.add_argument("--n_attack", type=int, default=3)
p.add_argument("--max_per_class", type=int, default=50000)
p.add_argument("--group_col", default=None, help="flow/session/IP column for grouped split")
p.add_argument("--time_col", default=None, help="timestamp column for temporal split")
p.add_argument("--drop_cols", nargs="*", default=[], help="IDs/IPs/timestamps to exclude from features")
p.add_argument("--out_dir", default="artifacts")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--inspect", action="store_true")
a = p.parse_args()
os.makedirs(a.out_dir, exist_ok=True)

# ---------- 1. Load ----------
files = [a.file] if a.file else sorted(glob.glob(os.path.join(a.data_dir, "**", "*.csv"), recursive=True))
assert files, "No CSV files found"
frames = []
for f in files:
    d = pd.read_csv(f, low_memory=False)
    d["_source_file"] = os.path.basename(f)
    frames.append(d)
df = pd.concat(frames, ignore_index=True)
df.columns = [c.strip() for c in df.columns]
print(f"Loaded {len(files)} files, shape={df.shape}")

if a.inspect or a.label_col is None:
    print("\nColumns & dtypes:\n", df.dtypes.to_string())
    print("\nFiles:", [os.path.basename(f) for f in files])
    for c in df.columns:
        if df[c].dtype == object and df[c].nunique() < 30:
            print(f"\nCandidate label '{c}':\n", df[c].value_counts().to_string())
    raise SystemExit("Re-run with --label_col set (and optionally --group_col/--time_col).")

# ---------- 2. Select classes ----------
counts = df[a.label_col].value_counts()
print("\nFull class distribution:\n", counts.to_string())
attacks = a.attack_labels or [c for c in counts.index if c != a.benign_label][: a.n_attack]
keep = [a.benign_label] + attacks
df = df[df[a.label_col].isin(keep)].copy()

# ---------- 3. Clean ----------
df = df.replace([np.inf, -np.inf], np.nan)
before = len(df)
df = df.drop_duplicates(subset=[c for c in df.columns if c != "_source_file"])
print(f"Dropped {before - len(df)} exact duplicate rows")

# ---------- 4. Cap per class (sampling, documented) ----------
parts = []
for lbl, g in df.groupby(a.label_col):
    parts.append(g.sample(min(len(g), a.max_per_class), random_state=a.seed))
df = pd.concat(parts).reset_index(drop=True)

# ---------- 5. Split (train/val/test) ----------
y = df[a.label_col].astype(str)
if a.time_col:
    df = df.sort_values(a.time_col).reset_index(drop=True)
    y = df[a.label_col].astype(str)
    n = len(df); i1, i2 = int(.6 * n), int(.8 * n)
    idx_tr, idx_va, idx_te = np.arange(0, i1), np.arange(i1, i2), np.arange(i2, n)
    split_kind = f"temporal on {a.time_col}"
elif a.group_col:
    g = df[a.group_col].astype(str)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=a.seed)
    idx_tr, idx_tmp = next(gss.split(df, y, g))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=a.seed)
    v, t = next(gss2.split(df.iloc[idx_tmp], y.iloc[idx_tmp], g.iloc[idx_tmp]))
    idx_va, idx_te = idx_tmp[v], idx_tmp[t]
    split_kind = f"grouped by {a.group_col}"
else:
    idx = np.arange(len(df))
    idx_tr, idx_tmp = train_test_split(idx, test_size=.4, stratify=y, random_state=a.seed)
    idx_va, idx_te = train_test_split(idx_tmp, test_size=.5, stratify=y.iloc[idx_tmp], random_state=a.seed)
    split_kind = "stratified random (no group/time column: possible session leakage)"
print("Split:", split_kind, "| sizes", len(idx_tr), len(idx_va), len(idx_te))

drop = set(a.drop_cols) | {a.label_col, "_source_file"}
if a.time_col: drop.add(a.time_col)
if a.group_col: drop.add(a.group_col)
X = df.drop(columns=[c for c in drop if c in df.columns])
cat_cols = [c for c in X.columns if X[c].dtype == object]
num_cols = [c for c in X.columns if c not in cat_cols]
Xtr, Xva, Xte = X.iloc[idx_tr], X.iloc[idx_va], X.iloc[idx_te]
ytr, yva, yte = y.iloc[idx_tr], y.iloc[idx_va], y.iloc[idx_te]

# ---------- 6. Preprocess (fit on train only) + model ----------
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), cat_cols),
])
clf = RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=2,
                             class_weight="balanced", n_jobs=-1, random_state=a.seed)
model = Pipeline([("pre", pre), ("rf", clf)])
model.fit(Xtr, ytr)

# ---------- 7. Evaluate ----------
res = {}
for name, (Xs, ys) in {"val": (Xva, yva), "test": (Xte, yte)}.items():
    pred = model.predict(Xs)
    res[name] = {"macro_f1": f1_score(ys, pred, average="macro"),
                 "report": classification_report(ys, pred, output_dict=True, zero_division=0)}
    print(f"\n=== {name} ===\n", classification_report(ys, pred, zero_division=0))
    print(confusion_matrix(ys, pred, labels=sorted(keep)))

# ---------- 8. Benign reference stats (TRAIN ONLY) for later tools ----------
ben = Xtr[ytr == a.benign_label][num_cols]
ref = {c: {"mean": float(ben[c].mean()), "std": float(ben[c].std()),
           "p01": float(ben[c].quantile(.01)), "p50": float(ben[c].median()),
           "p99": float(ben[c].quantile(.99))} for c in num_cols}
names = list(model.named_steps["pre"].get_feature_names_out())
imp = dict(sorted(zip(names, model.named_steps["rf"].feature_importances_), key=lambda t: -t[1]))

joblib.dump(model, f"{a.out_dir}/detector.joblib")
json.dump(ref, open(f"{a.out_dir}/benign_reference_stats.json", "w"), indent=1)
json.dump(imp, open(f"{a.out_dir}/global_feature_importance.json", "w"), indent=1)
json.dump({"files": [os.path.basename(f) for f in files], "classes_kept": keep,
           "max_per_class": a.max_per_class, "split": split_kind,
           "n_train/val/test": [len(idx_tr), len(idx_va), len(idx_te)],
           "numeric_features": num_cols, "categorical_features": cat_cols,
           "results": res}, open(f"{a.out_dir}/meta.json", "w"), indent=1, default=str)
print(f"\nSaved artifacts to {a.out_dir}/")