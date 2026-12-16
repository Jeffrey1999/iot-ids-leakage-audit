"""Quiet, uniform inference benchmark of the saved models (run alone, nothing else on the machine).

Per-packet streaming latency, 1 CPU thread, batch = 1 (an IoT gateway classifying packets as they arrive):
  ConnLite  : packet encoder + one GRUCell step on the connection's cached state
  XGB_ctx   : one predict() on [x_t, mean(previous), log1p(n)] (the running mean update itself is not timed)
Also batch-1024 throughput. Median of 2000 / 50 repetitions after warm-up. Model size = serialised file size.
Usage: ..\\.venv\\Scripts\\python.exe bench_latency.py
"""
import time, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn

torch.set_num_threads(1); os.environ["OMP_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
import xgboost as xgb

class Enc(nn.Module):
    def __init__(s, F, C, d):
        super().__init__(); s.enc = nn.Sequential(nn.Linear(F, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        s.gru = nn.GRU(d + 1, d, batch_first=True); s.head = nn.Linear(d, C)

rows = []
for ds, dn in [("Edge-IIoTset", "AttentiveSecure_v3_results_payload_conn"), ("TON_IoT", "TON_IoT_full_results")]:
    D = HERE / dn / "connlite"; z = np.load(HERE / dn / "split_cache.npz", allow_pickle=True)
    X = z["X_test"][:4096].astype(np.float32); F, C = X.shape[1], len(z["classes"])
    for pt in sorted(D.glob("ConnLite*_seed0.pt")):
        name = pt.stem.replace("_seed0", "")
        if not (name.startswith("ConnLite_") or name.startswith("ConnLiteKD_")): continue
        sd = torch.load(pt, map_location="cpu"); d = sd["enc.0.weight"].shape[0]
        m = Enc(F, C, d); m.load_state_dict(sd); m.eval()
        cell = nn.GRUCell(d + 1, d)
        cell.weight_ih.data, cell.weight_hh.data = m.gru.weight_ih_l0.data, m.gru.weight_hh_l0.data
        cell.bias_ih.data, cell.bias_hh.data = m.gru.bias_ih_l0.data, m.gru.bias_hh_l0.data
        one = torch.ones(1, 1); h = torch.zeros(1, d)
        def step(i, h):
            z_ = torch.cat([m.enc(torch.from_numpy(X[i:i + 1])), one], -1); h = cell(z_, h); return m.head(h), h
        with torch.inference_mode():
            for i in range(200): _, h = step(i, h)
            ts = []
            for i in range(2000):
                t = time.perf_counter(); _, h = step(i % 4096, h); ts.append(time.perf_counter() - t)
            xb = torch.from_numpy(X[:1024]); hb = torch.zeros(1024, d); ob = torch.ones(1024, 1); tb = []
            for _ in range(50):
                t = time.perf_counter(); m.head(cell(torch.cat([m.enc(xb), ob], -1), hb)); tb.append(time.perf_counter() - t)
        rows.append(dict(dataset=ds, model=name, size_kb=pt.stat().st_size / 1024,
                         params=sum(p.numel() for p in m.parameters()),
                         ms_per_packet=np.median(ts) * 1e3, packets_per_s_batch=1024 / np.median(tb)))
        print(rows[-1], flush=True)
    for ub in sorted(D.glob("XGB_ctx_K*_seed0.ubj")):
        name = ub.stem.replace("_seed0", "")
        m = xgb.XGBClassifier(); m.load_model(ub); m.set_params(n_jobs=1, device="cpu")
        nf = m.get_booster().num_features(); Xc = np.zeros((1024, nf), np.float32); Xc[:, :F] = X[:1024]
        for i in range(50): m.predict_proba(Xc[i:i + 1])
        ts = []
        for i in range(500):
            t = time.perf_counter(); m.predict_proba(Xc[i % 1024:i % 1024 + 1]); ts.append(time.perf_counter() - t)
        tb = []
        for _ in range(20):
            t = time.perf_counter(); m.predict_proba(Xc); tb.append(time.perf_counter() - t)
        rows.append(dict(dataset=ds, model=name, size_kb=ub.stat().st_size / 1024, params=np.nan,
                         ms_per_packet=np.median(ts) * 1e3, packets_per_s_batch=1024 / np.median(tb)))
        print(rows[-1], flush=True)
r = pd.DataFrame(rows).round(4); r.to_csv(HERE / "LATENCY_quiet.csv", index=False); print(r.to_string(index=False))
