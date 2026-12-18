import argparse, json, os
import numpy as np, pandas as pd, joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.model_selection import GroupShuffleSplit, train_test_split, ParameterGrid
from sklearn.base import clone

DEFAULT_DROP = ["src_ip", "dst_ip", "uid", "timestamp", "ue_id", "rnti", "cellid",
                "traffic_type", "attack_type", "attack_category", "_source_file", "frame.time"]

p = argparse.ArgumentParser()
p.add_argument("--file", required=True)
p.add_argument("--label_col", default="attack_category")
p.add_argument("--benign_label", default="benign")
p.add_argument("--attack_labels", nargs="*", default=["dos", "probe", "bruteforce"])
p.add_argument("--max_per_class", type=int, default=100000)
p.add_argument("--split", choices=["stratified", "holdout_type"], default="stratified")
p.add_argument("--holdout_types", nargs="*", default=[], help="attack_type values kept out of training (split=holdout_type)")
p.add_argument("--block_col", default="attack_type")
p.add_argument("--drop_cols", nargs="*", default=DEFAULT_DROP)
p.add_argument("--keep_cols", nargs="*", default=[], help="override: never drop these")
p.add_argument("--out_dir", default="artifacts")
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()
os.makedirs(a.out_dir, exist_ok=True)

# ---- 1. Load ----
df = pd.read_csv(a.file, low_memory=False, na_values=["-", "(empty)", ""])
df.columns = [c.strip() for c in df.columns]
print("Loaded", a.file, df.shape)
df = df.dropna(subset=[a.label_col])
print("Labelled rows:", len(df))
print("\nFull class distribution:\n", df[a.label_col].value_counts().to_string())
if "attack_type" in df:
    print("\nattack_type by category:\n", df.groupby([a.label_col, "attack_type"]).size().to_string())

'''Pre-processing begin'''
keep = [a.benign_label] + list(a.attack_labels)
df = df[df[a.label_col].isin(keep)].copy()


df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(axis=1, how="all")
# for c in df.columns:
#     if df[c].dtype == object and c not in (a.label_col, a.block_col):
#         conv = pd.to_numeric(df[c], errors="coerce")
#         if conv.notna().sum() >= 0.9 * df[c].notna().sum() and df[c].notna().any():
#             df[c] = conv
drop = (set(a.drop_cols) | {a.label_col}) - set(a.keep_cols)
feat_cols = [c for c in df.columns if c not in drop]
dedup_cols = feat_cols + [a.label_col] + ([a.block_col] if a.block_col in df.columns and a.block_col not in feat_cols else [])
before = df[a.label_col].value_counts()
df = df.drop_duplicates(subset=dedup_cols)   # duplicates judged on model features, not on unique ids
after = df[a.label_col].value_counts()
print("\nDuplicate feature-vectors removed (before -> after):")
for k in before.index:
    print(f"  {k}: {before[k]} -> {after.get(k, 0)}")


parts = []
for lbl, g in df.groupby(a.label_col, sort=False):
    if len(g) > a.max_per_class:
        g = g.iloc[np.linspace(0, len(g) - 1, a.max_per_class).astype(int)]
    parts.append(g)
df = pd.concat(parts).sort_index().reset_index(drop=True)
y = df[a.label_col].astype(str)
print("After cap:\n", y.value_counts().to_string())

'''Train/val/test split'''
rng_seed = a.seed
if a.split == "holdout_type":
    assert a.holdout_types, "--holdout_types required"
    bc = a.block_col
    held = df[bc].isin(a.holdout_types).values
    seen = np.arange(len(df))[~held]
    idx_tr, tmp = train_test_split(seen, test_size=.4, stratify=df[bc].iloc[seen], random_state=a.seed)
    idx_va, idx_te_seen = train_test_split(tmp, test_size=.5, stratify=df[bc].iloc[tmp], random_state=a.seed)
    idx_te = np.concatenate([idx_te_seen, np.arange(len(df))[held]])
    split_kind = f"stratified on seen {bc}; unseen types only in test: {a.holdout_types}"
else:
    idx = np.arange(len(df))
    sc = df[a.block_col] if a.block_col in df.columns else y
    idx_tr, tmp = train_test_split(idx, test_size=.4, stratify=sc, random_state=a.seed)
    idx_va, idx_te = train_test_split(tmp, test_size=.5, stratify=sc.iloc[tmp], random_state=a.seed)
    split_kind = "stratified random on attack_type"
print("\nSplit:", split_kind, "| sizes", len(idx_tr), len(idx_va), len(idx_te))

for nm, ix in [("train", idx_tr), ("val", idx_va), ("test", idx_te)]:
    print(nm, y.iloc[ix].value_counts().to_dict())

'''Features / preprocessing / model'''
drop = (set(a.drop_cols) | {a.label_col}) - set(a.keep_cols) # drop columns that are either explicitly requested or are the label column, unless they are in keep_cols
X = df.drop(columns=[c for c in drop if c in df.columns])

# Proint the columns that will be used as features
print("\nFeatures:"); print(X.columns.to_list())

cat_cols = [c for c in X.columns if X[c].dtype == object]
num_cols = [c for c in X.columns if c not in cat_cols]

print(f"\nFeatures: {len(num_cols)} numeric, {len(cat_cols)} categorical")
print("Numeric:", num_cols); print("Categorical:", cat_cols)
Xtr, Xva, Xte = X.iloc[idx_tr], X.iloc[idx_va], X.iloc[idx_te]
ytr, yva, yte = y.iloc[idx_tr], y.iloc[idx_va], y.iloc[idx_te]

# fit imputers on train only (all-NaN-in-train columns would be dropped by sklearn; handle explicitly)
num_cols = [c for c in num_cols if Xtr[c].notna().any()]
cat_cols = [c for c in cat_cols if Xtr[c].notna().any()] # drop all-NaN-in-train categorical columns (OrdinalEncoder cannot handle all-NaN)
Xtr, Xva, Xte = Xtr[num_cols + cat_cols], Xva[num_cols + cat_cols], Xte[num_cols + cat_cols]

# convert categorical columns to string (Because OrdinalEncoder requires string or numeric)
for c in cat_cols:
    Xtr[c] = Xtr[c].astype(str); Xva[c] = Xva[c].astype(str); Xte[c] = Xte[c].astype(str)

# preprocessing + model pipeline
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols), # median imputation + standard scaling for numeric features
    ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols), # ordinal encoding for categorical features (unknown categories in val/test -> -1)
])

'''Random Forest model'''
model = Pipeline([
    ("pre", pre), 
    ("rf", RandomForestClassifier(
        n_estimators=100, 
        max_depth=20, 
        min_samples_leaf=2,
        class_weight="balanced", 
        n_jobs=-1, 
        random_state=a.seed
        )
    )
    ])
model.fit(Xtr, ytr)

# ---- 7. Evaluate ----
res = {}
for nm, (Xs, ys) in {"val": (Xva, yva), "test": (Xte, yte)}.items():
    pr = model.predict(Xs)
    res[nm] = {
        "macro_f1": f1_score(ys, pr, average="macro"),
        "report": classification_report(ys, pr, output_dict=True, zero_division=0)
        }
    
    print(f"\n=== {nm} ===\n", classification_report(ys, pr, zero_division=0))
    print("labels:", sorted(keep)); print(confusion_matrix(ys, pr, labels=sorted(keep)))

# # per-attack_type attack detection rate on the test set (recall of 'not benign')
# if a.block_col in df.columns:
#     pr = model.predict(Xte); bt = df[a.block_col].iloc[idx_te].values
#     print("\nTest detection rate (predicted != benign) per", a.block_col)
#     det = {}
#     for t in sorted(set(bt)):
#         m = bt == t
#         if t == a.benign_label:
#             det[t] = float((pr[m] != a.benign_label).mean()); tag = "false-positive rate"
#         else:
#             det[t] = float((pr[m] != a.benign_label).mean()); tag = "[UNSEEN in training]" if t in a.holdout_types else ""
#         print(f"  {t}: {det[t]:.4f} (n={m.sum()}) {tag}")
#     res["detection_rate_per_type"] = det

# ---- 7. Evaluate: metrics for the report (plot them yourself from metrics.json) ----
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

classes = [str(c) for c in model.named_steps["rf"].classes_]
benign_i = classes.index(a.benign_label)
splits = {"val": (idx_va, Xva, yva), "test": (idx_te, Xte, yte)}
metrics, preds = {}, {}

for nm, (ix, Xs, ys) in splits.items():
    proba = model.predict_proba(Xs)
    pred = np.array(classes)[proba.argmax(1)]
    preds[nm] = (proba, pred)
    p, r, f, s = precision_recall_fscore_support(ys, pred, labels=classes, zero_division=0)
    is_att, pred_att = (ys != a.benign_label).values, pred != a.benign_label
    tp, fp = (is_att & pred_att).sum(), (~is_att & pred_att).sum()
    fn, tn = (is_att & ~pred_att).sum(), (~is_att & ~pred_att).sum()
    
    metrics[nm] = {
        "n": len(ys), "accuracy": accuracy_score(ys, pred),
        "macro_precision": p.mean(), "macro_recall": r.mean(), "macro_f1": f.mean(),
        "per_class": {c: {"precision": p[i], "recall": r[i], "f1": f[i], "support": s[i]} for i, c in enumerate(classes)},
        "confusion_matrix": {"labels": classes, "rows_true_cols_pred": confusion_matrix(ys, pred, labels=classes).tolist()},
        "binary_attack_vs_benign": {
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "false_positive_rate": fp / max(fp + tn, 1),
            "roc_auc": roc_auc_score(is_att, 1 - proba[:, benign_i]) if is_att.any() and (~is_att).any() else None}}

    print(f"{nm}: accuracy={metrics[nm]['accuracy']:.4f}  macro-F1={metrics[nm]['macro_f1']:.4f}  "
          f"binary FPR={metrics[nm]['binary_attack_vs_benign']['false_positive_rate']:.4f}")

# share of test flows of each attack_type that the detector flags as non-benign
if a.block_col in df.columns:
    bt, pred_te = df[a.block_col].iloc[idx_te].values, preds["test"][1]
    metrics["test"]["flagged_as_attack_by_attack_type"] = {
        t: {"rate": (pred_te[bt == t] != a.benign_label).mean(), "n": int((bt == t).sum()), "unseen_in_training": t in a.holdout_types}
        for t in sorted(set(bt))}

# ---- 8. Artifacts used by the agent ----
for nm, (ix, Xs, ys) in splits.items():
    proba, pred = preds[nm]
    out = pd.DataFrame({"row_id": ix, "split": nm})
    for c in ("uid", "src_ip", "dst_ip"):
        if c in df.columns:
            out[c] = df[c].iloc[ix].values
    if a.block_col in df.columns:
        out["attack_type"] = df[a.block_col].iloc[ix].values          # evaluation only, never shown to the agent
    out["true_label"], out["pred_label"] = ys.values, pred           # evaluation only
    out["confidence"], out["attack_score"] = proba.max(1), 1 - proba[:, benign_i]
    for j, c in enumerate(classes):
        out[f"proba_{c}"] = proba[:, j]
    out.to_csv(f"{a.out_dir}/predictions_{nm}.csv", index=False)
    Xs.assign(row_id=ix).to_csv(f"{a.out_dir}/features_{nm}.csv", index=False)

benign_train = Xtr[ytr == a.benign_label][num_cols]                   # reference statistics from TRAIN only
benign_ref = {c: {"mean": benign_train[c].mean(), "std": benign_train[c].std(), "p01": benign_train[c].quantile(.01),
                  "p50": benign_train[c].median(), "p99": benign_train[c].quantile(.99)} for c in num_cols}

joblib.dump(model, f"{a.out_dir}/detector.joblib")
json.dump(benign_ref, open(f"{a.out_dir}/benign_reference_stats.json", "w"), indent=1, default=float)
json.dump(metrics, open(f"{a.out_dir}/metrics.json", "w"), indent=1, default=float)
json.dump({"file": a.file, "classes_kept": keep, "max_per_class": a.max_per_class, "split": split_kind,
           "sizes_train_val_test": [len(idx_tr), len(idx_va), len(idx_te)],
           "numeric_features": num_cols, "categorical_features": cat_cols, "dropped_cols": sorted(drop)},
          open(f"{a.out_dir}/meta.json", "w"), indent=1)
print(f"Saved to {a.out_dir}/: detector.joblib, meta.json, benign_reference_stats.json, metrics.json, predictions_*.csv, features_*.csv")

# # ---- 8. Artifacts for the agent (benign stats from TRAIN only) ----
# ben = Xtr[ytr == a.benign_label][num_cols]
# ref = {c: {"mean": float(ben[c].mean()), "std": float(ben[c].std()),
#            "p01": float(ben[c].quantile(.01)), "p50": float(ben[c].median()),
#            "p99": float(ben[c].quantile(.99))} for c in num_cols}
# names = list(model.named_steps["pre"].get_feature_names_out())
# imp = dict(sorted(zip(names, model.named_steps["rf"].feature_importances_.tolist()), key=lambda t: -t[1]))
# joblib.dump(model, f"{a.out_dir}/detector.joblib")
# json.dump(ref, open(f"{a.out_dir}/benign_reference_stats.json", "w"), indent=1)
# json.dump(imp, open(f"{a.out_dir}/global_feature_importance.json", "w"), indent=1)
# json.dump({"file": a.file, "classes_kept": keep, "max_per_class": a.max_per_class,
#            "split": split_kind, "sizes_train_val_test": [len(idx_tr), len(idx_va), len(idx_te)],
#            "numeric_features": num_cols, "categorical_features": cat_cols,
#            "dropped_cols": sorted(drop), "results": res},
#           open(f"{a.out_dir}/meta.json", "w"), indent=1, default=str)
# print("\nTop features:", list(imp.items())[:10])
# print(f"Saved artifacts to {a.out_dir}/")