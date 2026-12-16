"""Collect the final connection-split results of both datasets into one table (FINAL_RESULTS.md + csv)."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
SETS = {"Edge-IIoTset": ("AttentiveSecure_v3_results_payload_conn", ["Fingerprinting", "Uploading", "SQL_injection"]),
        "TON_IoT (full)": ("TON_IoT_full_results", ["mitm", "backdoor", "ransomware"])}
MODELS = ["ConnLiteH_K16", "XGB_ctxH_K16", "ConnLite_K16", "ConnLiteKD_K16", "ConnLiteCB_K16", "XGB_ctx_K16",
          "XGBoost", "TabM_mini", "LightGBM", "Tiny_MLP", "Tiny_MLP_KD"]
md, allrows = ["# Final results (connection-grouped, leak-free splits; mean of 3 seeds)\n"], []
for ds, (dn, focus) in SETS.items():
    D = HERE / dn; z = np.load(D / "split_cache.npz", allow_pickle=True)
    y, C = z["y_test"], list(z["classes"]); nv = z["novel_test"] if "novel_test" in z.files else None
    res = pd.concat([pd.read_csv(D / s / "results.csv") for s in ["connlite", "bakeoff"] if (D / s / "results.csv").exists()])
    rows = []
    for m in MODELS:
        r = res[res.model == m]
        if r.empty: continue
        src = D / ("connlite" if (D / "connlite" / f"pred_{m}_seed0.npy").exists() else "bakeoff")
        preds = [np.load(f) for f in sorted(src.glob(f"pred_{m}_seed*.npy"))]
        row = {"dataset": ds, "model": m, "seeds": r.seed.nunique(),
               "macro_F1": r.macro_f1.mean() * 100, "std": r.macro_f1.std() * 100, "acc": r.accuracy.mean() * 100,
               "size_KB": r.size_kb.mean(), "CPU_ms": r.cpu1_single_ms.mean()}
        pcf = sorted(src.glob(f"perclass_{m}_seed*.csv")) or sorted((D / "bakeoff").glob(f"perclass_{m}_seed*.csv"))
        if pcf:
            pcs = pd.concat([pd.read_csv(f, index_col=0)["f1-score"] for f in pcf], axis=1).mean(axis=1) * 100
            for f in focus: row[f] = pcs[f]
        if preds:
            if nv is not None: row["novel_F1"] = np.mean([f1_score(y[nv], p[nv], average="macro") for p in preds]) * 100
        rows.append(row)
    t = pd.DataFrame(rows).round(2); allrows.append(t)
    md += [f"\n## {ds}\n", "```\n" + t.drop(columns="dataset").to_string(index=False) + "\n```", "\n"]
pd.concat(allrows).to_csv(HERE / "FINAL_RESULTS.csv", index=False)
open(HERE / "FINAL_RESULTS.md", "w").write("\n".join(md)); print("\n".join(md))
