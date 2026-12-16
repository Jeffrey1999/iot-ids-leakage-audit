"""Connection-level (cluster) bootstrap for macro-F1: 95% CIs per model and paired differences vs a reference.

Test rows are NOT independent (packets of one connection are correlated), so we resample whole connection blocks.
Each bootstrap replicate re-weights the same blocks for every model -> paired comparison. Seeds are averaged inside
each replicate. p = two-sided bootstrap p-value of the difference (share of replicates on the other side of 0, x2).
Usage: ..\\.venv\\Scripts\\python.exe stats_bootstrap.py [--B 2000]
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=2000); args = ap.parse_args()
SETS = {"Edge-IIoTset": ("AttentiveSecure_v3_results_payload_conn", "ConnLite_K16"),
        "TON_IoT": ("TON_IoT_full_results", "ConnLiteKD_K16")}
MODELS = ["ConnLite_K16", "ConnLiteKD_K16", "XGB_ctx_K16", "XGB_ctx_K1", "ConnLite_K1", "ConnLiteMean_K16",
          "ConnLite_K16_d32", "ConnLite_K16_d128", "ConnLite_K4", "ConnLite_K8", "ConnLite_K32",
          "XGBoost", "TabM_mini", "Tiny_MLP", "LightGBM", "Base_MLP", "Base_RandomForest"]

def macro_f1(cm):                                   # cm (..., C, C) rows = true
    tp = np.diagonal(cm, axis1=-2, axis2=-1); p = cm.sum(-2); t = cm.sum(-1)
    f = np.where(p + t > 0, 2 * tp / np.maximum(p + t, 1), 0)
    present = t > 0
    return (f * present).sum(-1) / present.sum(-1)

out = []
for ds, (dn, ref) in SETS.items():
    D = HERE / dn; z = np.load(D / "split_cache.npz", allow_pickle=True)
    y, g = z["y_test"], z["grp_test"]; C = len(z["classes"])
    gi = pd.factorize(g)[0]; G = gi.max() + 1
    rng = np.random.default_rng(0)
    W = rng.multinomial(G, np.full(G, 1 / G), size=args.B).astype(np.float32)   # (B, G) block weights
    scores = {}
    for m in MODELS:
        fs = []
        for sub in ["connlite", "bakeoff", "."]:
            fs = sorted((D / sub).glob(f"pred_{m}_seed*.npy"))
            if fs: break
        if not fs: continue
        reps, point = [], []
        for f in fs:
            p = np.load(f).astype(np.int64)
            cmg = np.zeros((G, C * C), np.float32); np.add.at(cmg, (gi, y * C + p), 1)
            point.append(macro_f1(cmg.sum(0).reshape(C, C)))
            reps.append(macro_f1((W @ cmg).reshape(args.B, C, C)))
        scores[m] = (np.mean(point), np.mean(reps, 0), len(fs))
    if ref not in scores: continue
    r0 = scores[ref][1]
    for m, (pt, rep, ns) in scores.items():
        lo, hi = np.percentile(rep, [2.5, 97.5]); dlt = rep - r0
        dlo, dhi = np.percentile(dlt, [2.5, 97.5])
        pval = min(1.0, 2 * min((dlt <= 0).mean(), (dlt >= 0).mean())) if m != ref else np.nan
        out.append(dict(dataset=ds, model=m, seeds=ns, macro_f1=pt * 100, ci_lo=lo * 100, ci_hi=hi * 100,
                        ref=ref, diff_vs_ref=(pt - scores[ref][0]) * 100, diff_lo=dlo * 100, diff_hi=dhi * 100, p=pval))
    print(f"{ds}: {G:,} test blocks, {len(scores)} models", flush=True)
r = pd.DataFrame(out).round(3); r.to_csv(HERE / "STATS_bootstrap.csv", index=False); print(r.to_string(index=False))
