"""TON_IoT (train_test_network.csv) leak ladder: how much do identities and duplicates inflate a standard pipeline?

  P0 common practice : all columns incl. src_ip/dst_ip/src_port/dst_port, no de-duplication, random split
  P1 drop identities : no IPs / src_port (dst_port kept as service), still no de-duplication
  P2 clean (ours)    : P1 + de-duplication before splitting
  IP_only            : a model that sees ONLY src_ip and dst_ip (how much the identity alone gives away)
Same XGBoost and same stratified 70/10/20 split recipe everywhere; 3 seeds. Categories ordinal-encoded.
Usage: ..\\.venv\\Scripts\\python.exe leak_ablation_toniot.py
"""
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score

HERE = Path(__file__).resolve().parent
d = pd.read_csv(HERE.parent / "TON_IoT" / "train_test_network.csv", dtype=str, low_memory=False)
y_all = pd.factorize(d["type"])[0]
TEXT = ["dns_query", "ssl_subject", "ssl_issuer", "http_uri", "http_user_agent", "weird_addl"]
IDS = ["src_ip", "dst_ip", "src_port"]
NUM = ["dst_port", "src_port", "duration", "src_bytes", "dst_bytes", "missed_bytes", "src_pkts", "src_ip_bytes",
       "dst_pkts", "dst_ip_bytes", "dns_qclass", "dns_qtype", "dns_rcode", "http_request_body_len",
       "http_response_body_len", "http_status_code", "http_trans_depth"]

def encode(cols):
    X = pd.DataFrame(index=d.index)
    for c in cols:
        if c in NUM: X[c] = pd.to_numeric(d[c], errors="coerce").fillna(0).astype(np.float32)
        else:
            v = d[c].astype(str).str.strip().replace({"0.0": "0", "-": "0", "": "0"})
            X[c] = pd.factorize(v)[0].astype(np.float32)
    return X

base = [c for c in d.columns if c not in TEXT + ["label", "type"]]
setups = {"P0_common_practice": (base, False), "P1_drop_identities": ([c for c in base if c not in IDS], False),
          "P2_clean_dedup": ([c for c in base if c not in IDS], True), "IP_only": (["src_ip", "dst_ip"], False)}
rows = []
for name, (cols, dedup) in setups.items():
    X = encode(cols); y = y_all
    if dedup:
        keep = ~pd.concat([X, pd.Series(y, name="_y")], axis=1).duplicated().values; X, y = X[keep], y[keep]
    Xa = X.values
    for seed in range(3):
        i_trva, i_te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)
        i_tr, i_va = train_test_split(i_trva, test_size=0.125, stratify=y[i_trva], random_state=seed)
        h_tr = set(pd.util.hash_pandas_object(pd.DataFrame(Xa[i_tr]), index=False).values)
        seen = pd.util.hash_pandas_object(pd.DataFrame(Xa[i_te]), index=False).isin(h_tr).mean()
        m = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.1, max_depth=8, tree_method="hist", n_jobs=6,
                              early_stopping_rounds=30, eval_metric="mlogloss", random_state=seed)
        m.fit(Xa[i_tr], y[i_tr], eval_set=[(Xa[i_va], y[i_va])], verbose=False); p = m.predict(Xa[i_te])
        rows.append(dict(setup=name, seed=seed, n_rows=len(y), n_features=Xa.shape[1], test_seen_in_train=seen * 100,
                         accuracy=accuracy_score(y[i_te], p) * 100, macro_f1=f1_score(y[i_te], p, average="macro") * 100))
        print(rows[-1], flush=True)
r = pd.DataFrame(rows); r.to_csv(HERE / "TON_IoT_results" / "leak_ladder.csv", index=False)
print(r.groupby("setup", sort=False).agg(["mean", "std"]).drop(columns="seed").round(2).to_string())
