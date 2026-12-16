"""Build every table (LaTeX) and figure (PDF/PNG) of the manuscript from the result files.
Re-run after any experiment finishes; missing results are skipped and shown as '--'.
Usage: ..\\.venv\\Scripts\\python.exe make_paper_assets.py   -> ../paper/tables/*.tex, ../paper/figs/*.pdf
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
P = HERE.parent / "paper"; (P / "tables").mkdir(parents=True, exist_ok=True); (P / "figs").mkdir(exist_ok=True)
EDGE, TON = HERE / "AttentiveSecure_v3_results_payload_conn", HERE / "TON_IoT_full_results"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})

def res(path):
    try: r = pd.read_csv(path)
    except FileNotFoundError: return None
    g = r.groupby("model"); return pd.DataFrame({"f1": g.macro_f1.mean() * 100, "sd": g.macro_f1.std() * 100,
                                                 "acc": g.accuracy.mean() * 100, "n": g.seed.nunique(),
                                                 "kb": g.size_kb.mean() if "size_kb" in r else np.nan})
def cell(df, m, col="f1", sd=True):
    if df is None or m not in df.index: return "--"
    v = df.loc[m]
    return f"{v[col]:.2f}" + (f"$\\pm${v['sd']:.2f}" if sd and col == "f1" and v["n"] > 1 and not np.isnan(v["sd"]) else "")
def write(name, s): (P / "tables" / f"{name}.tex").write_text(s, encoding="utf-8"); print("wrote", name)

# ---------- Table: leak ladder ----------
v2, v3b = res(HERE / "AttentiveSecure_v2_results/results.csv"), res(HERE / "AttentiveSecure_v3_results_base/results.csv")
v3p, v3pb = res(HERE / "AttentiveSecure_v3_results_payload/results.csv"), res(HERE / "AttentiveSecure_v3_results_payload/bakeoff/results.csv")
v3c, v3cb = res(EDGE / "results.csv"), res(EDGE / "bakeoff/results.csv")
tl = pd.read_csv(HERE / "TON_IoT_results/leak_ladder.csv") if (HERE / "TON_IoT_results/leak_ladder.csv").exists() else None
ca, cc = res(HERE / "CICIoT23_results_asis/bakeoff_cap1500000/results.csv"), res(HERE / "CICIoT23_results_clean/bakeoff_cap1500000/results.csv")
def tlr(s, c):
    if tl is None or s not in set(tl.setup): return "--"
    t = tl[tl.setup == s]; return f"{t[c].mean():.2f}"
L = [r"\begin{tabular}{llccc}", r"\toprule",
     r"Dataset & Protocol step & Model & Accuracy (\%) & Macro-F1 (\%) \\", r"\midrule",
     f"Edge-IIoTset & E0: raw strings one-hot, random packet split (common practice) & MLP & {cell(v2,'Base_MLP','acc')} & {cell(v2,'Base_MLP')} \\\\",
     f" & E1: + normalise empty-value spelling (``0''/``0.0'') & MLP & {cell(v3b,'Base_MLP','acc')} & {cell(v3b,'Base_MLP')} \\\\",
     f" & E2: + generic payload features & MLP & {cell(v3p,'Base_MLP','acc')} & {cell(v3p,'Base_MLP')} \\\\",
     f" & & XGBoost & {cell(v3pb,'XGBoost','acc')} & {cell(v3pb,'XGBoost')} \\\\",
     f" & E3: + connection-grouped split (ours) & MLP & {cell(v3c,'Base_MLP','acc')} & {cell(v3c,'Base_MLP')} \\\\",
     f" & & XGBoost & {cell(v3cb,'XGBoost','acc')} & {cell(v3cb,'XGBoost')} \\\\", r"\midrule",
     f"TON\\_IoT (train\\_test) & T0: IPs + ports kept, no de-dup., random split & XGBoost & {tlr('P0_common_practice','accuracy')} & {tlr('P0_common_practice','macro_f1')} \\\\",
     f" & T1: drop IPs/src\\_port, no de-dup. & XGBoost & {tlr('P1_drop_identities','accuracy')} & {tlr('P1_drop_identities','macro_f1')} \\\\",
     f" & T2: + de-duplicate before split & XGBoost & {tlr('P2_clean_dedup','accuracy')} & {tlr('P2_clean_dedup','macro_f1')} \\\\",
     f" & (control) only src\\_ip + dst\\_ip & XGBoost & {tlr('IP_only','accuracy')} & {tlr('IP_only','macro_f1')} \\\\", r"\midrule",
     f"CICIoT2023 & C0: as distributed & XGBoost & {cell(ca,'XGBoost','acc')} & {cell(ca,'XGBoost')} \\\\",
     f" & C1: drop IAT, de-dup., remove cross-split duplicates & XGBoost & {cell(cc,'XGBoost','acc')} & {cell(cc,'XGBoost')} \\\\",
     r"\bottomrule", r"\end{tabular}"]
write("leak_ladder", "\n".join(L))

# ---------- Table: main results (both datasets) ----------
lat = pd.read_csv(HERE / "LATENCY_quiet.csv") if (HERE / "LATENCY_quiet.csv").exists() else None
st = pd.read_csv(HERE / "STATS_bootstrap.csv") if (HERE / "STATS_bootstrap.csv").exists() else None
NAMES = {"ConnLite_K16": r"\textbf{ConnLite} ($K$=16)", "ConnLiteKD_K16": r"\textbf{ConnLite-KD} ($K$=16)",
         "XGB_ctx_K16": r"XGB-ctx ($K$=16)", "XGB_ctx_K1": r"XGB-ctx ($K$=1, no context)", "XGBoost": "XGBoost", "TabM_mini": "TabM-mini", "LightGBM": "LightGBM",
         "Tiny_MLP": "Tiny-MLP", "Base_MLP": "MLP", "Base_RandomForest": "Random forest"}
def main_table(D, ds, extra_models):
    a = res(D / "connlite/results.csv"); b = res(D / "bakeoff/results.csv"); c = res(D / "results.csv")
    allr = pd.concat([x for x in [a, b, c] if x is not None]); allr = allr[~allr.index.duplicated()]
    rows = []
    for m in ["ConnLite_K16", "ConnLiteKD_K16", "XGB_ctx_K16", "XGB_ctx_K1", "XGBoost", "TabM_mini", "LightGBM", "Tiny_MLP"] + extra_models:
        if m not in allr.index: continue
        ctx = "yes" if (("ConnLite" in m or "ctx" in m) and not m.endswith("_K1")) else "no"
        kb = allr.loc[m, "kb"]; ms = "--"
        if lat is not None:
            l = lat[(lat.dataset == ds) & (lat.model == m)]
            if len(l): ms, kb = f"{l.ms_per_packet.iloc[0]:.3f}", l.size_kb.iloc[0]
        dci = "--"
        if st is not None:
            s = st[(st.dataset == ds) & (st.model == m)]
            if len(s) and not np.isnan(s.p.iloc[0]): dci = f"{s.diff_vs_ref.iloc[0]:+.2f} [{s.diff_lo.iloc[0]:+.2f}, {s.diff_hi.iloc[0]:+.2f}]"
            elif len(s): dci = "ref."
        kbs = "--" if pd.isna(kb) else f"{kb:,.0f}"
        rows.append(f"{NAMES.get(m, m)} & {ctx} & {cell(allr, m)} & {dci} & {kbs} & {ms} \\\\")
    return rows
for D, ds, tag, ex in [(EDGE, "Edge-IIoTset", "edge", ["Base_MLP", "Base_RandomForest"]), (TON, "TON_IoT", "ton", [])]:
    write(f"main_{tag}", "\n".join([r"\begin{tabular}{lccccc}", r"\toprule",
          r"Model & Context & Macro-F1 (\%) & $\Delta$ vs ref. [95\% CI] & Size (KB) & ms/packet \\", r"\midrule"]
          + main_table(D, ds, ex) + [r"\bottomrule", r"\end{tabular}"]))

# ---------- Table: ablation ----------
def abl(D):
    a = res(D / "connlite/results.csv"); out = {}
    for m in ["ConnLite_K1", "ConnLite_K4", "ConnLite_K8", "ConnLite_K16", "ConnLite_K32", "ConnLiteMean_K16",
              "ConnLite_K16_d32", "ConnLite_K16_d128", "ConnLiteCB_K16", "ConnLiteKD_K16"]:
        out[m] = (cell(a, m), f"{a.loc[m,'kb']:.0f}" if a is not None and m in a.index else "--")
    return out
ae, at = abl(EDGE), abl(TON)
LAB = {"ConnLite_K1": "$K$=1 (no context)", "ConnLite_K4": "$K$=4", "ConnLite_K8": "$K$=8",
       "ConnLite_K16": r"$K$=16 (default, $d$=64, GRU)", "ConnLite_K32": "$K$=32", "ConnLiteMean_K16": "GRU $\\rightarrow$ masked mean pooling",
       "ConnLite_K16_d32": "$d$=32", "ConnLite_K16_d128": "$d$=128", "ConnLiteCB_K16": "+ class-balanced CE",
       "ConnLiteKD_K16": "+ class-balanced CE + distillation from XGB-ctx"}
write("ablation", "\n".join([r"\begin{tabular}{lcccc}", r"\toprule",
      r" & \multicolumn{2}{c}{Edge-IIoTset} & \multicolumn{2}{c}{TON\_IoT} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-5}",
      r"Variant & Macro-F1 & KB & Macro-F1 & KB \\", r"\midrule"]
      + [f"{LAB[m]} & {ae[m][0]} & {ae[m][1]} & {at[m][0]} & {at[m][1]} \\\\" for m in LAB] + [r"\bottomrule", r"\end{tabular}"]))

# ---------- Table: label-continuity shortcut ----------
def mixed_mask(z, g, K=16):
    y, r = z["y_test"], z["row_test"]; o = np.lexsort((r, g)); gs, ys = g[o], y[o]; n = len(y); bad = np.zeros(n, bool)
    for j in range(1, K):
        ok = np.r_[np.zeros(j, bool), gs[j:] == gs[:-j]]; bad |= ok & (np.r_[np.full(j, -1), ys[:-j]] != ys)
    m = np.zeros(n, bool); m[o] = bad; return m
def preds(D, m):
    for sub in ["connlite", "bakeoff", "."]:
        fs = sorted((D / sub).glob(f"pred_{m}_seed*.npy"))
        if fs: return [np.load(f) for f in fs]
    return []
SH = [("XGB_ctx_K1", "XGB-ctx $K$=1, no context"), ("ConnLite_K1", "ConnLite $K$=1, no context"), ("ConnLite_K16", "ConnLite (connection ctx.)"),
      ("XGB_ctx_K16", "XGB-ctx (connection ctx.)"), ("ConnLiteH_K16", "ConnLite-H (+ host-pair ctx.)"), ("XGB_ctxH_K16", "XGB-ctx-H (+ host-pair ctx.)")]
rows_sh = []
info = {}
for D, ds in [(EDGE, "Edge-IIoTset"), (TON, "TON_IoT")]:
    z = np.load(D / "split_cache.npz", allow_pickle=True); h = np.load(D / "host_ids.npz")
    y = z["y_test"]; mc, mh = mixed_mask(z, z["grp_test"]), mixed_mask(z, h["hgrp_test"])
    info[ds] = dict(n=len(y), mc=mc.sum(), mh=mh.sum())
    for m, lab in SH:
        ps = preds(D, m)
        if not ps: rows_sh.append((ds, lab, "--", "--", "--")); continue
        acc = lambda k: np.mean([np.mean(p[k] == y[k]) * 100 for p in ps])
        rows_sh.append((ds, lab, f"{acc(~(mc | mh)):.2f}", f"{acc(mc):.1f}", f"{acc(mh):.1f}"))
L = [r"\begin{tabular}{llccc}", r"\toprule", r"Dataset & Model & Pure context & Mixed connection ctx. & Mixed host-pair ctx. \\", r"\midrule"]
for i, (ds, lab, a, b, c) in enumerate(rows_sh):
    first = i == 0 or rows_sh[i - 1][0] != ds
    if first and i: L.append(r"\midrule")
    d_ = f"{ds.replace('_', chr(92) + '_')} ($n_c$={info[ds]['mc']:,}, $n_h$={info[ds]['mh']:,})" if first else ""
    L.append(f"{d_} & {lab} & {a} & {b} & {c} \\\\")
write("shortcut", "\n".join(L + [r"\bottomrule", r"\end{tabular}"]))

# ---------- Table: dst_port control (TON) ----------
nd = res(TON / "connlite_nodport/results.csv"); wd = res(TON / "connlite/results.csv")
write("nodport", "\n".join([r"\begin{tabular}{lcc}", r"\toprule", r"Model & with dst\_port & without dst\_port \\", r"\midrule"]
      + [f"{lab} & {cell(wd, m)} & {cell(nd, m)} \\\\" for m, lab in [("XGB_ctx_K1", "XGB-ctx ($K$=1, no context)"), ("XGB_ctx_K16", "XGB-ctx"),
                                                                  ("ConnLite_K16", "ConnLite"), ("ConnLiteKD_K16", "ConnLite-KD")]]
      + [r"\bottomrule", r"\end{tabular}"]))

# ---------- Figure: early detection ----------
fig, axs = plt.subplots(1, 2, figsize=(7, 2.4))
for ax, (D, ds) in zip(axs, [(EDGE, "Edge-IIoTset"), (TON, "TON_IoT")]):
    e = pd.read_csv(D / "connlite/early_detection.csv").groupby("model").mean(numeric_only=True).drop(columns="seed") * 100
    cols = list(e.columns); xl = ["1st", "2nd", "3-4", "5-8", "9-16", ">16"][:len(cols)]
    for m, st_, lab in [("ConnLite_K16", "o-", "ConnLite"), ("XGB_ctx_K16", "s--", "XGB-ctx"), ("ConnLite_K4", "^:", "ConnLite K=4")]:
        if m in e.index: ax.plot(range(len(cols)), e.loc[m, cols], st_, ms=3, lw=1, label=lab)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(xl); ax.set_title(ds); ax.set_xlabel("position of packet/flow in its connection")
    ax.set_ylim(30, 101); ax.grid(alpha=.3, lw=.5)
axs[0].set_ylabel("macro-F1 (%)"); axs[0].legend(frameon=False)
fig.tight_layout(); fig.savefig(P / "figs/early_detection.pdf"); fig.savefig(P / "figs/early_detection.png", dpi=200); plt.close(fig)

# ---------- Figure: size vs macro-F1 ----------
fig, axs = plt.subplots(1, 2, figsize=(7, 2.6))
for ax, (D, ds) in zip(axs, [(EDGE, "Edge-IIoTset"), (TON, "TON_IoT")]):
    r = pd.concat([x for x in [res(D / "connlite/results.csv"), res(D / "bakeoff/results.csv")] if x is not None])
    r = r[~r.index.duplicated()]
    for m, lab in [("ConnLite_K16", "ConnLite"), ("ConnLiteKD_K16", "ConnLite-KD"), ("XGB_ctx_K16", "XGB-ctx"), ("XGBoost", "XGBoost"),
                   ("TabM_mini", "TabM"), ("LightGBM", "LightGBM"), ("Tiny_MLP", "Tiny-MLP")]:
        if m not in r.index: continue
        ours = "ConnLite" in m
        ax.scatter(r.loc[m, "kb"], r.loc[m, "f1"], s=28 if ours else 16, marker="*" if ours else "o",
                   color="C3" if ours else "C0", zorder=3)
        ax.annotate(lab, (r.loc[m, "kb"], r.loc[m, "f1"]), fontsize=6.5, xytext=(3, 2), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("model size (KB, log)"); ax.set_title(ds); ax.grid(alpha=.3, lw=.5)
axs[0].set_ylabel("macro-F1 (%)")
fig.tight_layout(); fig.savefig(P / "figs/size_vs_f1.pdf"); fig.savefig(P / "figs/size_vs_f1.png", dpi=200); plt.close(fig)
print("done")
