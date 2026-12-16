"""Sidecar host-pair ids for the existing split caches (no re-preprocessing).

host-pair = unordered (IP_a, IP_b), ports ignored: all traffic between two hosts. It is used ONLY to group rows for
the causal host-pair context of ConnLite-H / XGB_ctxH -- the IP values themselves are never features.
Context is built inside each split separately, so a test row only ever sees earlier TEST rows of the same host pair.

Writes <dir>/host_ids.npz with hgrp_train / hgrp_val / hgrp_test aligned with split_cache.npz.
Usage:  ..\\.venv\\Scripts\\python.exe make_host_ids.py
"""
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent

def pair_hash(a, b):
    a, b = a.astype(str).values, b.astype(str).values
    lo, hi = np.where(a < b, a, b), np.where(a < b, b, a)
    return pd.util.hash_pandas_object(pd.Series(lo) + "|" + pd.Series(hi), index=False).values.astype(np.uint64)

def save(dirname, lookup):
    D = HERE / dirname; d = np.load(D / "split_cache.npz", allow_pickle=True)
    out = {}
    for s in ["train", "val", "test"]:
        out[f"hgrp_{s}"] = lookup(d[f"row_{s}"])
        print(f"  {dirname} {s}: {len(out[f'hgrp_{s}']):,} rows, {len(np.unique(out[f'hgrp_{s}'])):,} host pairs "
              f"(vs {len(np.unique(d[f'grp_{s}'])):,} connection blocks)", flush=True)
    np.savez(D / "host_ids.npz", **out)

# ---- Edge-IIoT: _row = line index in the raw CSV ----
src = HERE / "EdgeIIo Dataset" / "DNN-EdgeIIoT-dataset.csv"
e = pd.read_csv(src, usecols=["ip.src_host", "ip.dst_host"], dtype=str, low_memory=False)
H = pair_hash(e["ip.src_host"], e["ip.dst_host"]); del e
save("AttentiveSecure_v3_results_payload_conn", lambda r: H[r])

# ---- TON_IoT full: row = global index over Network_dataset_1..23 concatenated (same read as prep_toniot_full) ----
parts = []
for i in range(1, 24):
    t = pd.read_csv(HERE.parent / "TON_IoT" / f"Network_dataset_{i}.csv", usecols=["src_ip", "dst_ip"], dtype=str,
                    encoding="utf-8-sig")
    parts.append(pair_hash(t["src_ip"], t["dst_ip"])); del t
    print(f"  TON file {i} read", flush=True)
H = np.concatenate(parts); del parts
assert len(H) == 22_339_021, len(H)
save("TON_IoT_full_results", lambda r: H[r])
print("done")
