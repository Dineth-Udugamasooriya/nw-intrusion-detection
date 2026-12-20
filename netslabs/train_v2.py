"""
Part 1: Lightweight intrusion detector for NetsLab-5GORAN-IDD (Network_Dataset.csv).

Example:
  python part1_train_detector.py \
    --file ".../versions/4/Network_Dataset.csv" \
    --label_col attack_category --benign_label benign \
    --attack_labels dos probe bruteforce --max_per_class 100000

Design (state as justifications/limitations in the report):
- Single summary file (Zeek flow features, labelled), newest dataset version only.
- Zeek '-' treated as missing; numeric-looking text columns coerced to numbers.
- Columns that are entirely empty for the selected rows are dropped.
- Identifier / label-like columns are excluded from features (IPs, uid, timestamps,
  radio IDs, 'traffic_type', and BOTH label columns) to avoid shortcut learning.
- Exact duplicates dropped before splitting; per-class cap uses an evenly spaced
  subsample that preserves file order.
- Default split = 'blocked': within every attack_type, the first 60% of rows (file
  order ~ capture order) -> train, next 20% -> val, last 20% -> test. Neighbouring
  flows of one capture run therefore do not straddle train/test. Alternatives:
  --split grouped|temporal|stratified.
- Preprocessing + benign reference stats fit on TRAIN only.
- Imbalance: class_weight='balanced' + per-class cap.
"""
import argparse, json, os
import numpy as np, pandas as pd, joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

DEFAULT_DROP = ["src_ip", "dst_ip", "uid", "timestamp", "ue_id", "rnti", "cellid",
                "traffic_type", "attack_type", "attack_category", "_source_file", "frame.time"]

p = argparse.ArgumentParser()
p.add_argument("--file", required=True)
p.add_argument("--label_col", default="attack_category")
p.add_argument("--benign_label", default="benign")
p.add_argument("--attack_labels", nargs="*", default=["dos", "probe", "bruteforce"])
p.add_argument("--max_per_class", type=int, default=100000)
p.add_argument("--split", choices=["stratified", "holdout_type", "blocked", "grouped", "temporal"], default="stratified")
p.add_argument("--holdout_types", nargs="*", default=[], help="attack_type values kept out of training (split=holdout_type)")
p.add_argument("--block_col", default="attack_type")
p.add_argument("--group_col", default=None)
p.add_argument("--time_col", default=None)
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

# ---- 2. Select classes ----
keep = [a.benign_label] + list(a.attack_labels)
df = df[df[a.label_col].isin(keep)].copy()

# ---- 3. Clean ----
df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(axis=1, how="all")
for c in df.columns:
    if not pd.api.types.is_numeric_dtype(df[c]) and c not in (a.label_col, a.block_col):
        conv = pd.to_numeric(df[c], errors="coerce")
        if conv.notna().sum() >= 0.9 * df[c].notna().sum() and df[c].notna().any():
            df[c] = conv
drop = (set(a.drop_cols) | {a.label_col}) - set(a.keep_cols)
feat_cols = [c for c in df.columns if c not in drop]
dedup_cols = feat_cols + [a.label_col] + ([a.block_col] if a.block_col in df.columns and a.block_col not in feat_cols else [])
before = df[a.label_col].value_counts()
df = df.drop_duplicates(subset=dedup_cols)   # duplicates judged on model features, not on unique ids
after = df[a.label_col].value_counts()
print("\nDuplicate feature-vectors removed (before -> after):")
for k in before.index:
    print(f"  {k}: {before[k]} -> {after.get(k, 0)}")

# ---- 4. Cap per class (order-preserving stride) ----
parts = []
for lbl, g in df.groupby(a.label_col, sort=False):
    if len(g) > a.max_per_class:
        g = g.iloc[np.linspace(0, len(g) - 1, a.max_per_class).astype(int)]
    parts.append(g)
df = pd.concat(parts).sort_index().reset_index(drop=True)
y = df[a.label_col].astype(str)
print("After cap:\n", y.value_counts().to_string())

# ---- 5. Split ----
rng_seed = a.seed
if a.split == "blocked":
    bc = a.block_col if a.block_col in df else a.label_col
    tr, va, te = [], [], []
    for _, pos in df.groupby(bc).indices.items():
        pos = np.sort(pos); n = len(pos)
        i1, i2 = int(.6 * n), int(.8 * n)
        tr += list(pos[:i1]); va += list(pos[i1:i2]); te += list(pos[i2:])
    idx_tr, idx_va, idx_te = map(np.array, (tr, va, te))
    split_kind = f"blocked 60/20/20 in file order within each {bc}"
elif a.split == "temporal":
    assert a.time_col, "--time_col required"
    order = np.argsort(df[a.time_col].values)
    n = len(order); idx_tr, idx_va, idx_te = order[:int(.6*n)], order[int(.6*n):int(.8*n)], order[int(.8*n):]
    split_kind = f"temporal on {a.time_col}"
elif a.split == "grouped":
    assert a.group_col, "--group_col required"
    g = df[a.group_col].astype(str)
    idx_tr, tmp = next(GroupShuffleSplit(1, test_size=.4, random_state=a.seed).split(df, y, g))
    v, t = next(GroupShuffleSplit(1, test_size=.5, random_state=a.seed).split(df.iloc[tmp], y.iloc[tmp], g.iloc[tmp]))
    idx_va, idx_te = tmp[v], tmp[t]
    split_kind = f"grouped by {a.group_col}"
elif a.split == "holdout_type":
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
    split_kind = "stratified random on attack_type (rows are shuffled in the source; possible flow-level leakage)"
print("\nSplit:", split_kind, "| sizes", len(idx_tr), len(idx_va), len(idx_te))
for nm, ix in [("train", idx_tr), ("val", idx_va), ("test", idx_te)]:
    print(nm, y.iloc[ix].value_counts().to_dict())

# ---- 6. Features / preprocessing / model ----
drop = (set(a.drop_cols) | {a.label_col}) - set(a.keep_cols)
X = df.drop(columns=[c for c in drop if c in df.columns])
cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
num_cols = [c for c in X.columns if c not in cat_cols]
print(f"\nFeatures: {len(num_cols)} numeric, {len(cat_cols)} categorical")
print("Numeric:", num_cols); print("Categorical:", cat_cols)
Xtr, Xva, Xte = X.iloc[idx_tr], X.iloc[idx_va], X.iloc[idx_te]
ytr, yva, yte = y.iloc[idx_tr], y.iloc[idx_va], y.iloc[idx_te]

# fit imputers on train only (all-NaN-in-train columns would be dropped by sklearn; handle explicitly)
num_cols = [c for c in num_cols if Xtr[c].notna().any()]
cat_cols = [c for c in cat_cols if Xtr[c].notna().any()]
Xtr, Xva, Xte = Xtr[num_cols + cat_cols], Xva[num_cols + cat_cols], Xte[num_cols + cat_cols]
for c in cat_cols:
    Xtr[c] = Xtr[c].astype(str); Xva[c] = Xva[c].astype(str); Xte[c] = Xte[c].astype(str)

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
])
model = Pipeline([("pre", pre), ("rf", RandomForestClassifier(
    n_estimators=100, max_depth=20, min_samples_leaf=2,
    class_weight="balanced", n_jobs=-1, random_state=a.seed))])
model.fit(Xtr, ytr)

# ---- 7. Evaluate ----
res = {}
for nm, (Xs, ys) in {"val": (Xva, yva), "test": (Xte, yte)}.items():
    pr = model.predict(Xs)
    res[nm] = {"macro_f1": f1_score(ys, pr, average="macro"),
               "report": classification_report(ys, pr, output_dict=True, zero_division=0)}
    print(f"\n=== {nm} ===\n", classification_report(ys, pr, zero_division=0))
    print("labels:", sorted(keep)); print(confusion_matrix(ys, pr, labels=sorted(keep)))

# per-attack_type attack detection rate on the test set (recall of 'not benign')
if a.block_col in df.columns:
    pr = model.predict(Xte); bt = df[a.block_col].iloc[idx_te].values
    print("\nTest detection rate (predicted != benign) per", a.block_col)
    det = {}
    for t in sorted(set(bt)):
        m = bt == t
        if t == a.benign_label:
            det[t] = float((pr[m] != a.benign_label).mean()); tag = "false-positive rate"
        else:
            det[t] = float((pr[m] != a.benign_label).mean()); tag = "[UNSEEN in training]" if t in a.holdout_types else ""
        print(f"  {t}: {det[t]:.4f} (n={m.sum()}) {tag}")
    res["detection_rate_per_type"] = det


# ---- 7b. Full evaluation + retained predictions / class scores for the agent tools ----
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

classes = [str(c) for c in model.named_steps["rf"].classes_] # return the class labels that the random forrest learned during training

id_cols = [c for c in ["uid", "src_ip", "dst_ip", "src_port", "dst_port", "proto", "service"] if c in df.columns]
all_metrics = {}
for nm, ix, Xs, ys in [("val", idx_va, Xva, yva), ("test", idx_te, Xte, yte)]:
    proba = model.predict_proba(Xs)
    pred = np.array(classes)[proba.argmax(1)]
    pc = precision_recall_fscore_support(ys, pred, labels=classes, zero_division=0)
    mac = precision_recall_fscore_support(ys, pred, labels=classes, average="macro", zero_division=0)
    cm = confusion_matrix(ys, pred, labels=classes)
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    yb = (ys != a.benign_label).values
    pb = pred != a.benign_label
    tp, fp, fn, tn = (yb & pb).sum(), (~yb & pb).sum(), (yb & ~pb).sum(), (~yb & ~pb).sum()
    attack_score = 1.0 - proba[:, classes.index(a.benign_label)]
    m = {"split": nm, "n": int(len(ys)), "accuracy": float(accuracy_score(ys, pred)),
         "macro_precision": float(mac[0]), "macro_recall": float(mac[1]), "macro_f1": float(mac[2]),
         "binary_attack_detection": {
             "precision": float(tp / max(tp + fp, 1)), "recall": float(tp / max(tp + fn, 1)),
             "false_positive_rate": float(fp / max(fp + tn, 1)),
             "roc_auc": float(roc_auc_score(yb, attack_score)) if yb.any() and (~yb).any() else None}}
    per = pd.DataFrame({"class": classes, "precision": pc[0], "recall": pc[1], "f1": pc[2], "support": pc[3]})
    all_metrics[nm] = m
    per.to_csv(f"{a.out_dir}/per_class_{nm}.csv", index=False)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(f"{a.out_dir}/confusion_matrix_{nm}.csv")
    print(f"\n##### {nm.upper()} SUMMARY #####")
    print(f"accuracy={m['accuracy']:.4f}  macro-P={m['macro_precision']:.4f}  "
          f"macro-R={m['macro_recall']:.4f}  macro-F1={m['macro_f1']:.4f}")
    print(per.round(4).to_string(index=False))
    print("binary (benign vs any attack):", {k: (round(v, 4) if v is not None else None)
          for k, v in m["binary_attack_detection"].items()})
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
        for ax, mat, ttl, fmt in [(axs[0], cm, "Counts", "d"), (axs[1], cmn, "Row-normalised (recall)", ".2f")]:
            ax.imshow(mat, cmap="Blues", vmin=0)
            ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
            ax.set_xticklabels(classes, rotation=30, ha="right"); ax.set_yticklabels(classes)
            ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{nm}: {ttl}")
            for i in range(len(classes)):
                for j in range(len(classes)):
                    ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center",
                            color="white" if mat[i, j] > mat.max() * 0.6 else "black", fontsize=8)
        plt.tight_layout(); plt.savefig(f"{a.out_dir}/confusion_matrix_{nm}.png", dpi=150); plt.close()
    except ImportError:
        print("matplotlib not installed: skipped confusion-matrix figure (CSV saved)")

    # retained predictions + class scores + the feature rows (needed by agent tools)
    pf = df.iloc[ix][id_cols].copy()
    pf.insert(0, "row_id", ix); pf.insert(1, "split", nm)
    if a.block_col in df.columns:
        pf["attack_type"] = df[a.block_col].iloc[ix].values
    pf["true_label"] = ys.values; pf["pred_label"] = pred
    pf["confidence"] = proba.max(axis=1); pf["attack_score"] = attack_score
    for j, c in enumerate(classes):
        pf[f"proba_{c}"] = proba[:, j]
    pf.to_csv(f"{a.out_dir}/predictions_{nm}.csv", index=False)
    Xs.assign(row_id=ix).to_csv(f"{a.out_dir}/features_{nm}.csv", index=False)
json.dump(all_metrics, open(f"{a.out_dir}/metrics.json", "w"), indent=1)
print(f"\nSaved metrics.json, per_class_*.csv, confusion_matrix_*.csv/png, predictions_*.csv, features_*.csv -> {a.out_dir}/")

# ---- 8. Artifacts for the agent (benign stats from TRAIN only) ----
ben = Xtr[ytr == a.benign_label][num_cols]
ref = {c: {"mean": float(ben[c].mean()), "std": float(ben[c].std()),
           "p01": float(ben[c].quantile(.01)), "p50": float(ben[c].median()),
           "p99": float(ben[c].quantile(.99))} for c in num_cols}
names = list(model.named_steps["pre"].get_feature_names_out())
imp = dict(sorted(zip(names, model.named_steps["rf"].feature_importances_.tolist()), key=lambda t: -t[1]))
joblib.dump(model, f"{a.out_dir}/detector.joblib")
json.dump(ref, open(f"{a.out_dir}/benign_reference_stats.json", "w"), indent=1)
json.dump(imp, open(f"{a.out_dir}/global_feature_importance.json", "w"), indent=1)
json.dump({"file": a.file, "classes_kept": keep, "max_per_class": a.max_per_class,
           "split": split_kind, "sizes_train_val_test": [len(idx_tr), len(idx_va), len(idx_te)],
           "numeric_features": num_cols, "categorical_features": cat_cols,
           "dropped_cols": sorted(drop), "results": res},
          open(f"{a.out_dir}/meta.json", "w"), indent=1, default=str)
print("\nTop features:", list(imp.items())[:10])
print(f"Saved artifacts to {a.out_dir}/")

# # ---- 7b. Full evaluation + retained predictions / class scores for the agent tools ----
# classes = [str(c) for c in model.named_steps["rf"].classes_]
# id_cols = [c for c in ["uid", "src_ip", "dst_ip", "src_port", "dst_port", "proto", "service"] if c in df.columns]
# all_metrics = {}
# for nm, ix, Xs, ys in [("val", idx_va, Xva, yva), ("test", idx_te, Xte, yte)]:
#     proba = model.predict_proba(Xs)
#     pred = np.array(classes)[proba.argmax(1)]
#     pc = precision_recall_fscore_support(ys, pred, labels=classes, zero_division=0)
#     mac = precision_recall_fscore_support(ys, pred, labels=classes, average="macro", zero_division=0)
#     cm = confusion_matrix(ys, pred, labels=classes)
#     cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
#     yb = (ys != a.benign_label).values
#     pb = pred != a.benign_label
#     tp, fp, fn, tn = (yb & pb).sum(), (~yb & pb).sum(), (yb & ~pb).sum(), (~yb & ~pb).sum()
#     attack_score = 1.0 - proba[:, classes.index(a.benign_label)]
#     m = {"split": nm, "n": int(len(ys)), "accuracy": float(accuracy_score(ys, pred)),
#          "macro_precision": float(mac[0]), "macro_recall": float(mac[1]), "macro_f1": float(mac[2]),
#          "binary_attack_detection": {
#              "precision": float(tp / max(tp + fp, 1)), "recall": float(tp / max(tp + fn, 1)),
#              "false_positive_rate": float(fp / max(fp + tn, 1)),
#              "roc_auc": float(roc_auc_score(yb, attack_score)) if yb.any() and (~yb).any() else None}}
#     per = pd.DataFrame({"class": classes, "precision": pc[0], "recall": pc[1], "f1": pc[2], "support": pc[3]})
#     all_metrics[nm] = m
#     per.to_csv(f"{a.out_dir}/per_class_{nm}.csv", index=False)
#     pd.DataFrame(cm, index=classes, columns=classes).to_csv(f"{a.out_dir}/confusion_matrix_{nm}.csv")
#     print(f"\n##### {nm.upper()} SUMMARY #####")
#     print(f"accuracy={m['accuracy']:.4f}  macro-P={m['macro_precision']:.4f}  "
#           f"macro-R={m['macro_recall']:.4f}  macro-F1={m['macro_f1']:.4f}")
#     print(per.round(4).to_string(index=False))
#     print("binary (benign vs any attack):", {k: (round(v, 4) if v is not None else None)
#           for k, v in m["binary_attack_detection"].items()})
#     try:
#         matplotlib.use("Agg")
#         fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
#         for ax, mat, ttl, fmt in [(axs[0], cm, "Counts", "d"), (axs[1], cmn, "Row-normalised (recall)", ".2f")]:
#             ax.imshow(mat, cmap="Blues", vmin=0)
#             ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
#             ax.set_xticklabels(classes, rotation=30, ha="right"); ax.set_yticklabels(classes)
#             ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{nm}: {ttl}")
#             for i in range(len(classes)):
#                 for j in range(len(classes)):
#                     ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center",
#                             color="white" if mat[i, j] > mat.max() * 0.6 else "black", fontsize=8)
#         plt.tight_layout(); plt.savefig(f"{a.out_dir}/confusion_matrix_{nm}.png", dpi=150); plt.close()
#     except ImportError:
#         print("matplotlib not installed: skipped confusion-matrix figure (CSV saved)")

#     # retained predictions + class scores + the feature rows (needed by agent tools)
#     pf = df.iloc[ix][id_cols].copy()
#     pf.insert(0, "row_id", ix); pf.insert(1, "split", nm)
#     if a.block_col in df.columns:
#         pf["attack_type"] = df[a.block_col].iloc[ix].values
#     pf["true_label"] = ys.values; pf["pred_label"] = pred
#     pf["confidence"] = proba.max(axis=1); pf["attack_score"] = attack_score
#     for j, c in enumerate(classes):
#         pf[f"proba_{c}"] = proba[:, j]
#     pf.to_csv(f"{a.out_dir}/predictions_{nm}.csv", index=False)
#     Xs.assign(row_id=ix).to_csv(f"{a.out_dir}/features_{nm}.csv", index=False)
# json.dump(all_metrics, open(f"{a.out_dir}/metrics.json", "w"), indent=1)
# print(f"\nSaved metrics.json, per_class_*.csv, confusion_matrix_*.csv/png, predictions_*.csv, features_*.csv -> {a.out_dir}/")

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