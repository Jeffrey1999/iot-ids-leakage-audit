"""Full TON_IoT network data (Network_dataset_1..23.csv, 22.3M Zeek flow records) -> connection-grouped split cache
usable by run_bakeoff.py (--dir TON_IoT_full_results) and run_connlite.py (--dir TON_IoT_full_results).

Pass 1 (light columns only): connection key = (src_ip, dst_ip, dst_port), ordered by ts, cut into blocks of
         <= CHUNK flows. Class-capped sampling of WHOLE blocks (<= CAP rows per class; small classes kept whole).
         Size-balanced, per-class block assignment to train/val/test (70/10/20): no block in two splits.
Pass 2 (selected rows only, all columns): leak-free features -- identities (IPs, src_port, ts, uid) and free text
         are never features; dst_port kept as a numeric service indicator; categorical values normalised;
         rare categories -> "other"; log1p on counts; RobustScaler fitted on train.
No global de-duplication (repeated flows are real traffic and form the connection context). Instead
`novel_test` flags test rows whose feature vector never occurs in train, for a stricter secondary evaluation.
Usage (from this folder):  ..\\.venv\\Scripts\\python.exe prep_toniot_full.py [--cap 250000]
"""
import argparse, json, time, gc
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.preprocessing import RobustScaler, LabelEncoder

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--src", default=str(HERE.parent / "TON_IoT"))
ap.add_argument("--cap", type=int, default=250_000)
ap.add_argument("--chunk", type=int, default=1000)
args = ap.parse_args()
OUT = HERE / "TON_IoT_full_results"; OUT.mkdir(exist_ok=True)
FILES = [Path(args.src) / f"Network_dataset_{i}.csv" for i in range(1, 24)]
assert all(f.exists() for f in FILES), "missing Network_dataset_*.csv files"
rng = np.random.default_rng(42)
t0 = time.time()

# ---------------- pass 1: keys, time, label ----------------
parts = []
for fi, f in enumerate(FILES):
    d = pd.read_csv(f, usecols=["ts", "src_ip", "dst_ip", "dst_port", "type"], dtype=str, encoding="utf-8-sig")
    key = pd.util.hash_pandas_object(d["src_ip"] + "|" + d["dst_ip"] + "|" + d["dst_port"], index=False).values
    parts.append(pd.DataFrame({"key": key, "ts": pd.to_numeric(d["ts"], errors="coerce").values,
                               "y": d["type"].values, "file": np.int8(fi), "line": np.arange(len(d), dtype=np.int32)}))
    print(f"  pass1 {f.name}: {len(d):,} rows ({time.time()-t0:.0f}s)", flush=True)
    del d; gc.collect()
P = pd.concat(parts, ignore_index=True); del parts; gc.collect()
P["y"] = P["y"].astype("category")
print("total flows:", f"{len(P):,}"); print(P["y"].value_counts().to_string())
P["row"] = np.arange(len(P), dtype=np.int64)                      # global capture order (files are time-contiguous)
P = P.sort_values(["key", "ts", "row"], kind="stable")
newk = np.r_[True, P["key"].values[1:] != P["key"].values[:-1]]
pos = np.arange(len(P)) - np.maximum.accumulate(np.where(newk, np.arange(len(P)), 0))
blk = np.cumsum(newk | (pos % args.chunk == 0)) - 1                 # new block at each key change / every CHUNK flows
P["grp"] = blk
print(f"connection blocks: {blk.max()+1:,} ({time.time()-t0:.0f}s)", flush=True)

# block majority label and size
G = P.groupby("grp", sort=False).agg(n=("y", "size"), lab=("y", lambda s: s.value_counts().index[0]))
sel_blocks, side = [], {}
for lab, part in G.groupby("lab", observed=True):
    order = part.index.values[rng.permutation(len(part))]
    cum = np.cumsum(part.loc[order, "n"].values)
    take = order[np.r_[0, cum[:-1]] < args.cap] if cum[-1] > args.cap else order   # whole blocks up to the cap
    tot = part.loc[take, "n"].sum(); prev = np.r_[0, np.cumsum(part.loc[take, "n"].values)[:-1]]
    for b, p in zip(take, prev):
        side[b] = 2 if p < 0.2 * tot else (1 if p < 0.3 * tot else 0)
    print(f"  {lab:12s} blocks {len(part):8,} rows {cum[-1]:10,} -> sampled {tot:9,}", flush=True)
S = P[P["grp"].isin(side.keys())].copy(); del P; gc.collect()
S["side"] = S["grp"].map(side).astype(np.int8)
print(f"sampled rows: {len(S):,} | blocks {S['grp'].nunique():,} ({time.time()-t0:.0f}s)", flush=True)

# ---------------- pass 2: full columns for selected rows ----------------
ID_COLS = ["ts", "uid", "src_ip", "dst_ip", "src_port"]
TEXT_COLS = ["dns_query", "ssl_subject", "ssl_issuer", "http_uri", "http_user_agent", "weird_addl"]
NUM_COLS = ["dst_port", "duration", "src_bytes", "dst_bytes", "missed_bytes", "src_pkts", "src_ip_bytes",
            "dst_pkts", "dst_ip_bytes", "dns_qclass", "dns_qtype", "dns_rcode", "http_request_body_len",
            "http_response_body_len", "http_status_code", "http_trans_depth"]
rows = []
for fi, f in enumerate(FILES):
    want = S.loc[S["file"] == fi, "line"].values
    if len(want) == 0: continue
    d = pd.read_csv(f, dtype=str, encoding="utf-8-sig")
    d = d.drop(columns=[c for c in ID_COLS + TEXT_COLS + ["label"] if c in d.columns]).iloc[np.sort(want)]
    d["file"], d["line"] = fi, np.sort(want)
    rows.append(d); print(f"  pass2 {f.name}: kept {len(d):,} ({time.time()-t0:.0f}s)", flush=True)
D = pd.concat(rows, ignore_index=True); del rows; gc.collect()
D = D.merge(S[["file", "line", "grp", "row", "side"]], on=["file", "line"], how="left", validate="1:1")
CAT_COLS = [c for c in D.columns if c not in NUM_COLS + ["type", "file", "line", "grp", "row", "side"]]
EMPTY = {"-", "0", "0.0", "", "nan", "none", "(empty)"}
def norm(v):
    s = str(v).strip()
    if s.lower() in EMPTY: return "-"
    try:
        x = float(s); return str(int(x)) if x.is_integer() else s
    except ValueError:
        return s
X = pd.DataFrame(index=D.index)
for c in NUM_COLS:
    v = pd.to_numeric(D[c].where(~D[c].isin(["-", ""]), "0"), errors="coerce").fillna(0).astype(np.float32)
    X[c] = v if c == "dst_port" else np.log1p(v.clip(lower=0))
cat_df = pd.DataFrame({c: D[c].map(norm) for c in CAT_COLS})
for c in CAT_COLS:
    vc = cat_df[c].value_counts(); cat_df[c] = cat_df[c].where(cat_df[c].isin(vc[vc >= 20].index), "other")
X = pd.concat([X, pd.get_dummies(cat_df, dtype=np.float32)], axis=1)
X = X.loc[:, X.nunique() > 1]
FEATURES = list(X.columns)
le = LabelEncoder(); y = le.fit_transform(D["type"].values); CLASSES = list(le.classes_)
side, grp, row = D["side"].values, D["grp"].values, D["row"].values
Xa = X.values.astype(np.float32); del X, cat_df; gc.collect()
tr, va, te = side == 0, side == 1, side == 2
assert not (set(grp[tr]) & set(grp[te])), "block leak between train and test"
sc = RobustScaler().fit(Xa[tr])
prep = lambda m: np.clip(sc.transform(Xa[m]), -10, 10).astype(np.float32)
h_tr = set(pd.util.hash_pandas_object(pd.DataFrame(Xa[tr]), index=False).values)
novel = ~pd.util.hash_pandas_object(pd.DataFrame(Xa[te]), index=False).isin(h_tr).values
counts = pd.DataFrame({"Train": np.bincount(y[tr], minlength=len(CLASSES)), "Val": np.bincount(y[va], minlength=len(CLASSES)),
                       "Test": np.bincount(y[te], minlength=len(CLASSES)),
                       "Test_novel": np.bincount(y[te][novel], minlength=len(CLASSES))}, index=CLASSES)
counts.loc["Total"] = counts.sum(); counts.to_csv(OUT / "dataset_counts.csv"); print(counts.to_string())
np.savez(OUT / "split_cache.npz", X_train=prep(tr), X_val=prep(va), X_test=prep(te),
         y_train=y[tr], y_val=y[va], y_test=y[te], grp_train=grp[tr], grp_val=grp[va], grp_test=grp[te],
         row_train=row[tr], row_val=row[va], row_test=row[te], novel_test=novel,
         features=np.array(FEATURES, dtype=object), classes=np.array(CLASSES, dtype=object))
json.dump({"features": FEATURES, "classes": CLASSES, "cap": args.cap, "chunk": args.chunk,
           "total_flows": 22339021}, open(OUT / "meta.json", "w"), indent=1)
print(f"features {len(FEATURES)} | novel test rows {novel.mean()*100:.1f}% | saved {OUT/'split_cache.npz'} ({time.time()-t0:.0f}s)")
