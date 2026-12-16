"""CICIoT2023 (pre-split train/validation/test CSVs, 46 features, 34 classes) -> split caches for run_bakeoff.py.

  CICIoT23_results_asis/   as distributed: all 46 features (incl. IAT), duplicates kept
  CICIoT23_results_clean/  leak-free: IAT dropped (capture-timestamp artefact: IAT alone = 96.9% accuracy),
                           each split deduplicated, val/test rows whose feature vector occurs in train removed
Both use the same preprocessing otherwise: signed log1p, RobustScaler fitted on train, clip to [-10, 10].
Usage (from this folder):  ..\\.venv\\Scripts\\python.exe prep_ciciot23.py
"""
import json, numpy as np, pandas as pd
from pathlib import Path
from sklearn.preprocessing import RobustScaler, LabelEncoder

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "CICIOT23" / "CICIOT23"
S = {}
for s in ["train", "validation", "test"]:
    d = pd.read_csv(ROOT / s / f"{s}.csv", dtype={"label": str})
    num = d.columns.drop("label"); d[num] = d[num].astype(np.float32)
    S[s] = d; print(s, d.shape, flush=True)
FEAT_ALL = list(S["train"].columns.drop("label"))
le = LabelEncoder().fit(S["train"].label)
CLASSES = list(le.classes_)

def build(name, feats, clean):
    out = HERE / f"CICIoT23_results_{name}"; out.mkdir(exist_ok=True)
    parts, log = {}, {}
    seen = None
    for s in ["train", "validation", "test"]:
        d = S[s][feats + ["label"]]
        n0 = len(d)
        if clean:
            h = pd.util.hash_pandas_object(d[feats], index=False)
            keep = ~h.duplicated().values
            if s == "train":
                seen = set(h.values[keep])
            else:
                keep &= ~h.isin(seen).values
            d = d[keep]
        log[s] = {"before": n0, "after": len(d)}
        parts[s] = d
        print(f"  [{name}] {s}: {n0:,} -> {len(d):,}", flush=True)
    tf = lambda a: np.sign(a) * np.log1p(np.abs(a))
    sc = RobustScaler().fit(tf(parts["train"][feats].values))
    P = lambda d: np.clip(sc.transform(tf(d[feats].values)), -10, 10).astype(np.float32)
    Y = lambda d: le.transform(d.label.values)
    counts = pd.DataFrame({s: pd.Series(Y(parts[s])).value_counts().reindex(range(len(CLASSES))).fillna(0).astype(int).values
                           for s in parts}, index=CLASSES)
    counts.loc["Total"] = counts.sum(); counts.to_csv(out / "dataset_counts.csv")
    np.savez(out / "split_cache.npz", X_train=P(parts["train"]), X_val=P(parts["validation"]), X_test=P(parts["test"]),
             y_train=Y(parts["train"]), y_val=Y(parts["validation"]), y_test=Y(parts["test"]),
             features=np.array(feats, dtype=object), classes=np.array(CLASSES, dtype=object))
    json.dump({"features": feats, "classes": CLASSES, "clean": clean, "rows": log}, open(out / "meta.json", "w"), indent=1)
    print("  saved", out / "split_cache.npz", flush=True)

build("asis", FEAT_ALL, clean=False)
build("clean", [f for f in FEAT_ALL if f != "IAT"], clean=True)
