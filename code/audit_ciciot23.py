"""Leakage audit of the (pre-split) CICIoT2023 CSVs: class balance, duplicates within / across splits,
and single-feature predictive power (a feature that alone nearly solves the task is a red flag)."""
import sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "CICIOT23" / "CICIOT23"
S = {s: pd.read_csv(ROOT / s / f"{s}.csv", dtype={"label": str}, engine="c") for s in ["train", "validation", "test"]}
for s, d in S.items():
    num = d.columns.drop("label"); S[s][num] = d[num].astype(np.float32)
    print(f"{s:10s} {d.shape}")
tr, te = S["train"], S["test"]
FEAT = list(tr.columns.drop("label"))
print("\nclasses:", tr.label.nunique()); print(tr.label.value_counts().to_string())

# ---- duplicates ----
h = {s: pd.util.hash_pandas_object(d[FEAT], index=False) for s, d in S.items()}
print(f"\nduplicate feature rows inside train: {h['train'].duplicated().sum():,} ({h['train'].duplicated().mean()*100:.2f}%)")
for s in ["validation", "test"]:
    inside = h[s].isin(set(h["train"].values))
    print(f"{s} rows whose exact feature vector also occurs in train: {inside.sum():,} ({inside.mean()*100:.2f}%)")
    print("   by class (top):", (S[s].assign(x=inside.values).groupby("label").x.mean() * 100).round(1)
          .sort_values(ascending=False).head(6).to_dict())

# ---- single-feature power: depth-8 tree on ONE feature, 34-class macro-F1 on a test sample ----
rng = np.random.default_rng(0)
itr = rng.choice(len(tr), min(1_000_000, len(tr)), replace=False)
ite = rng.choice(len(te), min(300_000, len(te)), replace=False)
ytr, yte = tr.label.values[itr], te.label.values[ite]
res = []
for f in FEAT:
    m = DecisionTreeClassifier(max_depth=8, random_state=0).fit(tr[f].values[itr, None], ytr)
    res.append((f, f1_score(yte, m.predict(te[f].values[ite, None]), average="macro"),
                (m.predict(te[f].values[ite, None]) == yte).mean()))
r = pd.DataFrame(res, columns=["feature", "macro_f1_alone", "acc_alone"]).sort_values("macro_f1_alone", ascending=False)
print("\nsingle-feature power (34 classes; chance macro-F1 ~ 0.03):"); print(r.head(12).round(4).to_string(index=False))
m = DecisionTreeClassifier(max_depth=12, random_state=0).fit(tr[FEAT].values[itr], ytr)
print(f"\nall features, depth-12 tree: macro-F1 {f1_score(yte, m.predict(te[FEAT].values[ite]), average='macro'):.4f}")
noiat = [f for f in FEAT if f != "IAT"]
m = DecisionTreeClassifier(max_depth=12, random_state=0).fit(tr[noiat].values[itr], ytr)
print(f"without IAT, depth-12 tree: macro-F1 {f1_score(yte, m.predict(te[noiat].values[ite]), average='macro'):.4f}")
print("\nIAT by class (median, IQR):")
print(tr.groupby("label").IAT.describe(percentiles=[.25, .5, .75])[["25%", "50%", "75%"]].sort_values("50%").round(0).to_string())
