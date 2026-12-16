import sys, numpy as np, pandas as pd
from sklearn.metrics import f1_score
D = sys.argv[1]; z = np.load(D + "/split_cache.npz", allow_pickle=True); h = np.load(D + "/host_ids.npz")
y, r, C = z["y_test"], z["row_test"], list(z["classes"])
for key, g in [("connection", z["grp_test"]), ("host-pair", h["hgrp_test"])]:
    order = np.lexsort((r, g)); gs, ys = g[order], y[order]; n = len(y)
    same = np.zeros(n); cnt = np.zeros(n)
    for j in range(1, 16):
        ok = np.r_[np.zeros(j, bool), gs[j:] == gs[:-j]]
        prev = np.r_[np.full(j, -1), ys[:-j]]
        same += ok & (prev == ys); cnt += ok
    pur = np.full(n, np.nan); pur[order] = np.where(cnt > 0, same / np.maximum(cnt, 1), np.nan)
    pure = np.nan_to_num(pur, nan=1) == 1
    print(f"{key:10s} context: rows whose ALL previous-15 context flows share their label: {pure.mean()*100:.1f}% "
          f"| mean same-label share {np.nanmean(pur)*100:.1f}%")
    if key == "host-pair":
        for m in sys.argv[2:]:
            p = np.load(f"{D}/connlite/pred_{m}_seed0.npy")
            print(f"   {m:15s} macro-F1 pure-context rows {f1_score(y[pure], p[pure], average='macro')*100:.2f} | "
                  f"MIXED-context rows ({(~pure).sum():,}) {f1_score(y[~pure], p[~pure], average='macro')*100:.2f} acc {np.mean(p[~pure]==y[~pure])*100:.2f}")
