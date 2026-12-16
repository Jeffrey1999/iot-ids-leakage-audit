"""Leak-free preprocessing of TON_IoT network data (train_test_network.csv) -> split cache for run_bakeoff.py.

Leaks handled (see audit printout):
  * identity columns: src_ip, dst_ip, src_port are dropped (attacker IP nearly identifies the class)
  * duplicates: >50% of rows are exact copies once identities are dropped -> deduplicated before splitting
  * free-text fields (dns_query, ssl_subject/issuer, http_uri, http_user_agent, weird_addl) dropped
  * categorical spellings are checked per class (like Edge-IIoT's "0" vs "0.0") and normalised
Usage (from this folder):  ..\\.venv\\Scripts\\python.exe prep_toniot.py [--keep-dst-port | --no-dst-port]
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, LabelEncoder

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(HERE.parent / "TON_IoT" / "train_test_network.csv"))
ap.add_argument("--no-dst-port", action="store_true", help="also drop dst_port (stricter, testbed-agnostic)")
args = ap.parse_args()
OUT = HERE / ("TON_IoT_results" + ("_nodstport" if args.no_dst_port else ""))
OUT.mkdir(exist_ok=True)

d = pd.read_csv(args.data, low_memory=False, dtype=str)
print("raw", d.shape)
LABEL = "type"
ID_COLS = ["src_ip", "dst_ip", "src_port"] + (["dst_port"] if args.no_dst_port else [])
TEXT_COLS = ["dns_query", "ssl_subject", "ssl_issuer", "http_uri", "http_user_agent", "weird_addl"]
NUM_COLS = ["dst_port", "duration", "src_bytes", "dst_bytes", "missed_bytes", "src_pkts", "src_ip_bytes",
            "dst_pkts", "dst_ip_bytes", "dns_qclass", "dns_qtype", "dns_rcode", "http_request_body_len",
            "http_response_body_len", "http_status_code", "http_trans_depth"]
NUM_COLS = [c for c in NUM_COLS if c not in ID_COLS]
CAT_COLS = [c for c in d.columns if c not in NUM_COLS + ID_COLS + TEXT_COLS + ["label", LABEL]]

# ---- audit: spelling artefacts in "empty" values, per class ----
EMPTY = {"-", "0", "0.0", "", "nan", "none", "(empty)"}
print("\nempty-value spellings by class (a spelling used only by some classes = potential artefact):")
for c in CAT_COLS + NUM_COLS:
    s = d[c].astype(str).str.strip().str.lower()
    e = s[s.isin(EMPTY)]
    if e.nunique() > 1:
        t = pd.crosstab(d.loc[e.index, LABEL], e)
        flag = (t > 0).sum(axis=0).min() < t.shape[0]
        print(f"  {c:22s} spellings {list(t.columns)}{'  <-- class-dependent' if flag else ''}")

def norm(v):
    s = str(v).strip()
    if s.lower() in EMPTY: return "-"
    try:
        f = float(s); return str(int(f)) if f.is_integer() else s
    except ValueError:
        return s

X = d.drop(columns=ID_COLS + TEXT_COLS + ["label"])
for c in NUM_COLS:
    X[c] = pd.to_numeric(X[c].map(lambda v: "0" if str(v).strip() in ("-", "") else v), errors="coerce").fillna(0)
for c in CAT_COLS:
    X[c] = X[c].map(norm)
    top = X[c].value_counts()
    keep = top[top >= 20].index                       # rare categories -> "other"
    X[c] = X[c].where(X[c].isin(keep), "other")

n0 = len(X)
X = X.drop_duplicates(keep="first").reset_index(drop=True)
print(f"\nremoved {n0 - len(X):,} duplicate rows ({(n0-len(X))/n0*100:.1f}%) -> {len(X):,}")
y_raw = X.pop(LABEL).values
X = pd.get_dummies(X, columns=CAT_COLS, dtype=np.float32).astype(np.float32)
X = X.loc[:, X.nunique() > 1]
for c in NUM_COLS:                                    # heavy-tailed counts
    if c in X and c != "dst_port": X[c] = np.log1p(X[c].clip(lower=0))
FEATURES = list(X.columns)
le = LabelEncoder(); y = le.fit_transform(y_raw); CLASSES = list(le.classes_)
print(f"features {len(FEATURES)} | classes {CLASSES}")

idx = np.arange(len(y))
i_trval, i_te = train_test_split(idx, test_size=0.2, stratify=y, random_state=42)
i_tr, i_va = train_test_split(i_trval, test_size=0.125, stratify=y[i_trval], random_state=42)
Xa = X.values
sc = RobustScaler().fit(Xa[i_tr])
p = lambda i: np.clip(sc.transform(Xa[i]), -10, 10).astype(np.float32)
counts = pd.DataFrame({"After dedup": pd.Series(y_raw).value_counts().reindex(CLASSES),
                       "Train": np.bincount(y[i_tr], minlength=len(CLASSES)),
                       "Val": np.bincount(y[i_va], minlength=len(CLASSES)),
                       "Test": np.bincount(y[i_te], minlength=len(CLASSES))}, index=CLASSES)
counts.loc["Total"] = counts.sum(); counts.to_csv(OUT / "dataset_counts.csv"); print(counts)
np.savez(OUT / "split_cache.npz", X_train=p(i_tr), X_val=p(i_va), X_test=p(i_te),
         y_train=y[i_tr], y_val=y[i_va], y_test=y[i_te],
         features=np.array(FEATURES, dtype=object), classes=np.array(CLASSES, dtype=object))
json.dump({"features": FEATURES, "classes": CLASSES, "dropped_identity": ID_COLS}, open(OUT / "meta.json", "w"), indent=1)
print("saved", OUT / "split_cache.npz")
