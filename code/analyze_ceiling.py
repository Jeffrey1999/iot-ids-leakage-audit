"""(1) Ceiling analysis: how many rows share an identical feature vector but have different labels
after the v2 preprocessing, and the best macro-F1 any classifier could reach on them.
(2) Inspect the dropped payload / URI columns for the hard classes."""
import sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
DATA = HERE / "EdgeIIo Dataset" / "DNN-EdgeIIoT-dataset.csv"
LABEL = "Attack_type"
DROP_COLS = ["frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
             "http.file_data", "http.request.full_uri", "icmp.transmit_timestamp",
             "http.request.uri.query", "tcp.options", "tcp.payload", "tcp.srcport",
             "tcp.dstport", "udp.port", "mqtt.msg"]
TEXT_COLS = ["http.file_data", "http.request.full_uri", "http.request.uri.query", "tcp.payload",
             "tcp.options", "mqtt.msg", "http.referer", "http.request.method", "dns.qry.name.len", "mqtt.topic"]

df = pd.read_csv(DATA, low_memory=False)
df = df.dropna(how="any")
# dedup exactly as v2 does (on the frame AFTER dropping DROP_COLS)
kept = df.drop(columns=DROP_COLS)
mask = ~kept.duplicated(keep="first")
df, kept = df[mask].reset_index(drop=True), kept[mask].reset_index(drop=True)
print("rows after v2 dedup:", len(df))

# ---- (1) ceiling: group by full feature vector (labels excluded) ----
feat_cols = [c for c in kept.columns if c not in ("Attack_label", LABEL)]
key = pd.util.hash_pandas_object(kept[feat_cols].astype(str), index=False)
y = df[LABEL].values
g = pd.DataFrame({"k": key.values, "y": y})
n_lab = g.groupby("k")["y"].nunique()
conf_keys = n_lab[n_lab > 1].index
in_conf = g.k.isin(conf_keys)
print(f"\nfeature vectors with >1 label: {len(conf_keys):,}; rows involved: {in_conf.sum():,} ({in_conf.mean()*100:.2f}%)")
# Bayes-optimal (on this data): predict majority label of each identical-feature group
maj = g.groupby("k")["y"].agg(lambda s: s.value_counts().index[0])
y_best = g.k.map(maj).values
print(f"ceiling accuracy {np.mean(y_best == y)*100:.2f}% | ceiling macro-F1 {f1_score(y, y_best, average='macro')*100:.2f}")
pc = pd.Series(f1_score(y, y_best, average=None, labels=sorted(set(y))), index=sorted(set(y)))
print("per-class ceiling F1:\n", (pc * 100).round(2).to_string())
print("\nrows in label-conflict groups, by class:\n", g[in_conf].y.value_counts().to_string())

# ---- (2) payload / URI columns for hard classes ----
pd.set_option("display.max_colwidth", 120); pd.set_option("display.width", 250)
hard = ["SQL_injection", "XSS", "Uploading", "Password", "Fingerprinting", "Normal", "Vulnerability_scanner"]
for c in TEXT_COLS:
    print(f"\n##### {c}")
    for cls in hard:
        s = df.loc[df[LABEL] == cls, c].astype(str)
        nz = s[~s.isin(["0", "0.0", "nan", ""])]
        print(f"  {cls:22s} non-empty {len(nz)/max(len(s),1)*100:5.1f}% | nunique {s.nunique():7d} | top: "
              + " || ".join(f"{v[:60]!r}({n})" for v, n in nz.value_counts().head(3).items()))
