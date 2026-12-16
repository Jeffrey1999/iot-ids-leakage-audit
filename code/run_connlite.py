"""ConnLite: lightweight connection-context detector for Edge-IIoTset (connection-grouped, leak-free split).

Each packet is classified from itself + up to K-1 EARLIER packets of the same connection (causal, no look-ahead).
  ConnLite_K{K}   shared packet encoder MLP (F-64-64) -> GRU(64) over the K-packet window -> linear head.
                  Deployed as a stream: per packet = 1 encoder pass + 1 GRUCell step on the connection's state.
  XGB_ctx_K{K}    fair strong baseline: XGBoost on [x_t, mean(x_{t-K+1..t-1}), n_context].
Packet-level baselines (K=1) are in <dir>/bakeoff (Tiny_MLP, XGBoost, TabM_mini).
Reports macro-F1, per-class F1, size, 1-thread CPU streaming latency, and F1 by packet position in connection
(early detection).

Usage (from this folder):
    ..\\.venv\\Scripts\\python.exe run_connlite.py --quick
    ..\\.venv\\Scripts\\python.exe run_connlite.py
"""
import os, time, copy, gc, argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as Fn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, f1_score

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="AttentiveSecure_v3_results_payload_conn")
ap.add_argument("--Ks", nargs="+", type=int, default=[16, 4])
ap.add_argument("--runs", nargs="+", default=["ConnLite", "XGB_ctx"],
                choices=["ConnLite", "ConnLiteCB", "ConnLiteKD", "XGB_ctx", "ConnLiteH", "XGB_ctxH", "ConnLiteMean"],
                help="ConnLiteCB = class-balanced loss; ConnLiteKD = class-balanced + distillation from XGB_ctx_K16 "
                     "(teacher of the same seed must already exist in <dir>/connlite)")
ap.add_argument("--kd-alpha", type=float, default=0.5, help="weight of the distillation term")
ap.add_argument("--kd-T", type=float, default=2.0, help="distillation temperature")
ap.add_argument("--d", type=int, default=64, help="hidden width (ablation); name gets _d{d} if != 64")
ap.add_argument("--drop-feat", nargs="*", default=[], help="feature names removed (e.g. dst_port; D'hooge et al. 2022)")
ap.add_argument("--tag", default="", help="suffix of the output folder, e.g. _nodport")
ap.add_argument("--KH", type=int, default=16, help="host-pair context length for ConnLiteH / XGB_ctxH")
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--quick", action="store_true")
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--xgb-gpu", action="store_true", help="train XGBoost on the GPU (default CPU: GPU+XGBoost load trips this PC's power supply)")
args = ap.parse_args()

DIR = HERE / args.dir
OUT = DIR / (("connlite_QUICK" if args.quick else "connlite") + args.tag); OUT.mkdir(exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
XGB_DEV = "cuda" if (args.xgb_gpu and DEV.type == "cuda") else "cpu"
N_THREADS = int(os.environ.get("IDS_THREADS", "6"))   # limit CPU load (this PC powers off under sustained full load)
torch.set_num_threads(N_THREADS)
d = np.load(DIR / "split_cache.npz", allow_pickle=True)
CLASSES = list(d["classes"]); C = len(CLASSES)
SPL = {}
FEATS = list(d["features"]); keepf = np.array([f not in args.drop_feat for f in FEATS])
assert all(f in FEATS for f in args.drop_feat), args.drop_feat
for s in ["train", "val", "test"]:
    SPL[s] = dict(X=np.ascontiguousarray(d[f"X_{s}"][:, keepf]) if args.drop_feat else d[f"X_{s}"],
                  y=d[f"y_{s}"], g=d[f"grp_{s}"], r=d[f"row_{s}"])
if any(k.endswith("H") for k in args.runs):      # host-pair ids (make_host_ids.py): grouping only, never features
    hd = np.load(DIR / "host_ids.npz")
    for s in SPL: SPL[s]["h"] = hd[f"hgrp_{s}"]; assert len(SPL[s]["h"]) == len(SPL[s]["y"])
SEEDS, MAX_EPOCHS = args.seeds, 30
if args.quick:                                   # keep whole connections: sample groups
    rng = np.random.default_rng(0)
    for s in ["train", "val", "test"]:          # ~6% of connections, but >= 5 connections of every class
        gl = pd.DataFrame({"g": SPL[s]["g"], "y": SPL[s]["y"]}).groupby("g").y.first()
        pick = np.concatenate([rng.choice(v.index.values, max(5, int(len(v) * 0.06)) if len(v) > 5 else len(v),
                                          replace=False) for _, v in gl.groupby(gl)])
        keep = np.isin(SPL[s]["g"], pick)
        SPL[s] = {k: v[keep] for k, v in SPL[s].items()}
    SEEDS, MAX_EPOCHS = [0], 3
F = SPL["train"]["X"].shape[1]
print({s: len(v["y"]) for s, v in SPL.items()}, "| features", F, "| device", DEV, flush=True)

def context_index(g, r, K):
    """ctx[i, j] = index of the packet j steps before i in the same connection (j=0 is i itself), -1 if none.
    Returned oldest -> newest along axis 1 (column K-1 is the packet itself)."""
    n = len(g)
    order = np.lexsort((r, g))                   # by connection, then capture order
    gs = g[order]
    start = np.r_[True, gs[1:] != gs[:-1]]
    pos = np.arange(n) - np.maximum.accumulate(np.where(start, np.arange(n), 0))
    ctx = np.full((n, K), -1, dtype=np.int64)
    for j in range(K):
        ok = pos >= j
        src = np.where(ok, order[np.clip(np.arange(n) - j, 0, None)], -1)
        ctx[order, K - 1 - j] = src
    position = np.empty(n, dtype=np.int64); position[order] = pos
    return ctx, position

# ---------------- model ----------------
class ConnLite(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(F, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.gru = nn.GRU(d + 1, d, batch_first=True)      # +1: "packet present" flag (left padding)
        self.head = nn.Linear(d, C)
    def forward(self, x, m):                                 # x (B,K,F), m (B,K) float
        h = self.enc(x) * m.unsqueeze(-1)
        out, _ = self.gru(torch.cat([h, m.unsqueeze(-1)], -1))
        return self.head(out[:, -1])
    # streaming step for deployment latency: state h (1, d)
    def step(self, x1, h):
        e = self.enc(x1)
        z = torch.cat([e, torch.ones(len(x1), 1)], -1)
        h = self.gru_cell(z, h)
        return self.head(h), h
    def make_cell(self):                                    # GRUCell with the trained GRU weights
        c = nn.GRUCell(self.gru.input_size, self.gru.hidden_size)
        c.weight_ih.data, c.weight_hh.data = self.gru.weight_ih_l0.data.clone(), self.gru.weight_hh_l0.data.clone()
        c.bias_ih.data, c.bias_hh.data = self.gru.bias_ih_l0.data.clone(), self.gru.bias_hh_l0.data.clone()
        self.gru_cell = c

class ConnLiteMean(nn.Module):
    """Ablation: same encoder, GRU replaced by a masked mean over the window, head on [h_t, mean]."""
    def __init__(self, d=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(F, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.head = nn.Linear(2 * d, C)
    def forward(self, x, m):
        h = self.enc(x) * m.unsqueeze(-1); mean = h.sum(1) / m.sum(1, keepdim=True).clamp_min(1)
        return self.head(torch.cat([h[:, -1], mean], -1))
    def step(self, x1, s):                                  # streaming: running window sum kept outside
        e = self.enc(x1); return self.head(torch.cat([e, (s + e) / 2], -1)), s
    def make_cell(self): pass

class ConnLiteH(nn.Module):
    """ConnLite + a second GRU over the last KH flows of the same HOST PAIR (any port): sees scans / sweeps
    that are spread over many short connections. Shared packet encoder; heads on [h_conn, h_host]."""
    def __init__(self, d=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(F, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.gru = nn.GRU(d + 1, d, batch_first=True); self.gru_h = nn.GRU(d + 1, d, batch_first=True)
        self.head = nn.Linear(2 * d, C)
    def _run(self, gru, x, m):
        h = self.enc(x) * m.unsqueeze(-1); out, _ = gru(torch.cat([h, m.unsqueeze(-1)], -1)); return out[:, -1]
    def forward(self, x, m, xh, mh):
        return self.head(torch.cat([self._run(self.gru, x, m), self._run(self.gru_h, xh, mh)], -1))
    def step(self, x1, h, hh):                               # streaming: 1 encoder pass + 2 GRUCell steps
        z = torch.cat([self.enc(x1), torch.ones(len(x1), 1)], -1)
        h, hh = self.cell(z, h), self.cell_h(z, hh)
        return self.head(torch.cat([h, hh], -1)), h, hh
    def make_cell(self):
        def cell(g):
            c = nn.GRUCell(g.input_size, g.hidden_size)
            c.weight_ih.data, c.weight_hh.data = g.weight_ih_l0.data.clone(), g.weight_hh_l0.data.clone()
            c.bias_ih.data, c.bias_hh.data = g.bias_ih_l0.data.clone(), g.bias_hh_l0.data.clone(); return c
        self.cell, self.cell_h = cell(self.gru), cell(self.gru_h)

def n_params(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)

RES = OUT / "results.csv"
def done(name, seed): return RES.exists() and ((pd.read_csv(RES).pipe(lambda r: (r.model == name) & (r.seed == seed))).any())

def record(name, seed, y_pred, position, size_kb, nparam, train_s, lat, extra=None):
    yt = SPL["test"]["y"]
    p, r, f, _ = precision_recall_fscore_support(yt, y_pred, average="macro", zero_division=0)
    _, _, fw, _ = precision_recall_fscore_support(yt, y_pred, average="weighted", zero_division=0)
    row = dict(model=name, seed=seed, accuracy=accuracy_score(yt, y_pred), macro_precision=p, macro_recall=r,
               macro_f1=f, weighted_f1=fw, params=nparam, size_kb=size_kb, train_seconds=train_s,
               cpu1_single_ms=lat, **(extra or {}))
    pd.DataFrame([row]).to_csv(RES, mode="a", header=not RES.exists(), index=False)
    rep = classification_report(yt, y_pred, labels=range(C), target_names=CLASSES, digits=4, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(OUT / f"perclass_{name}_seed{seed}.csv")
    np.save(OUT / f"pred_{name}_seed{seed}.npy", y_pred.astype(np.int8))
    # early detection: macro-F1 by position of the packet inside its connection
    bins = [(0, 0), (1, 1), (2, 3), (4, 7), (8, 15), (16, 10**9)]
    ed = {f"pos{a}-{b if b < 10**9 else 'inf'}": f1_score(yt[(position >= a) & (position <= b)],
                                                          y_pred[(position >= a) & (position <= b)], average="macro")
          for a, b in bins if ((position >= a) & (position <= b)).any()}
    pd.DataFrame([dict(model=name, seed=seed, **ed)]).to_csv(OUT / "early_detection.csv", mode="a",
                                                             header=not (OUT / "early_detection.csv").exists(), index=False)
    print(f"  -> acc {row['accuracy']:.4f} | macro-F1 {f:.4f} | size {size_kb:.0f} KB | CPU1 {lat:.3f} ms/packet", flush=True)

# ---------------- training ConnLite ----------------
def teacher_soft_labels(seed):
    """Soft predictions of the XGB_ctx_K16 teacher (same seed) on the TRAIN split, for distillation."""
    import xgboost as xgb
    path = OUT / f"XGB_ctx_K16_seed{seed}.ubj"
    assert path.exists(), f"teacher {path} missing: run --runs XGB_ctx --Ks 16 first"
    t = xgb.XGBClassifier(); t.load_model(path); t.set_params(device=XGB_DEV, n_jobs=N_THREADS)
    Xtr, _ = ctx_features("train", 16)
    p = t.predict_proba(Xtr).astype(np.float32); del Xtr; gc.collect()
    print(f"  teacher train acc {(p.argmax(1) == SPL['train']['y']).mean():.4f}", flush=True)
    return p

def run_connlite(K, seed, kind="ConnLite"):
    name = f"{kind}_K{K}" + (f"_d{args.d}" if args.d != 64 else "")
    cb, kd, hst = kind in ("ConnLiteCB", "ConnLiteKD"), kind == "ConnLiteKD", kind == "ConnLiteH"
    torch.manual_seed(seed); np.random.seed(seed)
    soft = torch.from_numpy(teacher_soft_labels(seed)).to(DEV) if kd else None
    # class-balanced CE weights ~ n_c^-0.5, normalised to mean 1 (same recipe as the v2 focal-loss alpha)
    n_c = np.bincount(SPL["train"]["y"], minlength=C).astype(np.float64)
    W = torch.tensor((1 / np.maximum(n_c, 1)) ** 0.5 / ((1 / np.maximum(n_c, 1)) ** 0.5).mean(),
                     dtype=torch.float32, device=DEV) if cb else None
    def train_loss(logits, y, idx):
        ce = Fn.cross_entropy(logits, y, weight=W)
        if not kd: return ce
        T_ = args.kd_T; t = soft[idx].clamp_min(1e-6) ** (1 / T_); t = t / t.sum(1, keepdim=True)
        kl = Fn.kl_div(Fn.log_softmax(logits / T_, -1), t, reduction="batchmean") * T_ * T_
        return args.kd_alpha * kl + (1 - args.kd_alpha) * ce
    T = {}
    for s in SPL:
        ctx, pos = context_index(SPL[s]["g"], SPL[s]["r"], K)
        Xg = torch.from_numpy(np.vstack([SPL[s]["X"], np.zeros((1, F), np.float32)])).to(DEV)   # last row = pad
        n = len(SPL[s]["y"])
        T[s] = dict(X=Xg, ctx=torch.from_numpy(np.where(ctx < 0, n, ctx)).to(DEV),
                    m=torch.from_numpy((ctx >= 0).astype(np.float32)).to(DEV),
                    y=torch.from_numpy(SPL[s]["y"]).long().to(DEV), pos=pos)
        if hst:
            hc, _ = context_index(SPL[s]["h"], SPL[s]["r"], args.KH)
            T[s]["hctx"] = torch.from_numpy(np.where(hc < 0, n, hc)).to(DEV)
            T[s]["hm"] = torch.from_numpy((hc >= 0).astype(np.float32)).to(DEV)
    def batch(s, idx):
        t = T[s]; c = t["ctx"][idx]
        if hst: return (t["X"][c], t["m"][idx], t["X"][t["hctx"][idx]], t["hm"][idx]), t["y"][idx]
        return (t["X"][c], t["m"][idx]), t["y"][idx]
    def eval_loss_pred(model, s, bs=8192):
        model.eval(); L, P, n = 0.0, [], len(T[s]["y"])
        with torch.no_grad():
            for i in range(0, n, bs):
                idx = torch.arange(i, min(i + bs, n), device=DEV); inp, y = batch(s, idx)
                lg = model(*inp); L += Fn.cross_entropy(lg, y, reduction="sum").item(); P.append(lg.argmax(1))
        return L / n, torch.cat(P).cpu().numpy()
    model = (ConnLiteH(args.d) if hst else ConnLiteMean(args.d) if kind == "ConnLiteMean" else ConnLite(args.d)).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    best, best_state, wait, ntr = float("inf"), None, 0, len(T["train"]["y"])
    t0 = time.time()
    for ep in range(MAX_EPOCHS):
        model.train(); te = time.time(); perm = torch.randperm(ntr, device=DEV)
        for i in range(0, ntr, 1024):
            idx = perm[i:i+1024]; inp, y = batch("train", idx)
            loss = train_loss(model(*inp), y, idx)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        vl, _ = eval_loss_pred(model, "val")
        print(f"  epoch {ep+1:2d}/{MAX_EPOCHS} {time.time()-te:5.1f}s - val_loss {vl:.5f} - lr {opt.param_groups[0]['lr']:.1e}", flush=True)
        sched.step(vl)
        if vl < best: best, wait, best_state = vl, 0, copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= 4: print("  early stopping"); break
    model.load_state_dict(best_state); train_s = time.time() - t0
    _, y_pred = eval_loss_pred(model, "test")
    # streaming CPU latency: one packet = encoder + 1 GRUCell step, 1 thread
    mc = copy.deepcopy(model).cpu().eval(); mc.make_cell()
    x1 = torch.from_numpy(SPL["test"]["X"][:1]); h = torch.zeros(1, args.d)
    nthr = torch.get_num_threads(); torch.set_num_threads(1)
    with torch.inference_mode():
        st = (h, torch.zeros(1, args.d)) if hst else (h,)
        for _ in range(20): mc.step(x1, *st)
        ts = []
        for _ in range(300):
            t = time.perf_counter(); mc.step(x1, *st); ts.append(time.perf_counter() - t)
    torch.set_num_threads(nthr)
    torch.save(model.state_dict(), OUT / f"{name}_seed{seed}.pt")
    record(name, seed, y_pred, T["test"]["pos"], n_params(model) * 4 / 1024, n_params(model), train_s,
           float(np.median(ts) * 1000), {"epochs": ep + 1, "K": K})
    del T, model; gc.collect(); torch.cuda.empty_cache() if DEV.type == "cuda" else None

# ---------------- XGBoost with context features ----------------
def ctx_features(s, K, key="g"):
    ctx, pos = context_index(SPL[s][key], SPL[s]["r"], K)
    X = SPL[s]["X"]; prev = ctx[:, :-1]; valid = prev >= 0
    # accumulate the mean of the previous packets column by column (never materialise the (n, K-1, F) window:
    # that is ~9.5 GB for K=16 on Edge-IIoT and exhausts this machine's 16 GB of RAM)
    mean = np.zeros_like(X)
    for j in range(prev.shape[1]):
        v = valid[:, j]; mean[v] += X[prev[v, j]]
    cnt = valid.sum(1, keepdims=True).astype(np.float32)
    mean /= np.maximum(cnt, 1)
    return np.hstack([X, mean, np.log1p(cnt)]).astype(np.float32), pos

def run_xgb_ctx(K, seed, host=False):
    import xgboost as xgb
    name = f"XGB_ctx{'H' if host else ''}_K{K}"
    def feats(s):
        Xc, pos = ctx_features(s, K)
        if not host: return Xc, pos
        Xh, _ = ctx_features(s, args.KH, key="h"); F_ = SPL[s]["X"].shape[1]
        out = np.hstack([Xc, Xh[:, F_:]]); del Xc, Xh; gc.collect(); return out, pos   # [x, conn mean, n, host mean, n]
    Xtr, _ = feats("train"); Xva, _ = feats("val"); Xte, pos = feats("test")
    m = xgb.XGBClassifier(n_estimators=2000 if not args.quick else 100, learning_rate=0.1, max_depth=8, subsample=0.8,
                          colsample_bytree=0.8, tree_method="hist", device=XGB_DEV,
                          eval_metric="mlogloss", early_stopping_rounds=50, random_state=seed, n_jobs=N_THREADS)
    t0 = time.time(); m.fit(Xtr, SPL["train"]["y"], eval_set=[(Xva, SPL["val"]["y"])], verbose=False); ts = time.time() - t0
    y_pred = m.predict(Xte)
    m.set_params(device="cpu", n_jobs=1); x1 = Xte[:1]; m.predict(x1); tt = []
    for _ in range(100):
        t = time.perf_counter(); m.predict(x1); tt.append(time.perf_counter() - t)
    path = OUT / f"{name}_seed{seed}.ubj"; m.save_model(path)
    record(name, seed, y_pred, pos, path.stat().st_size / 1024, 0, ts, float(np.median(tt) * 1000),
           {"n_trees": m.best_iteration + 1, "K": K})

for seed in SEEDS:
    for K in args.Ks:
        for kind in args.runs:
            name = f"{kind}_K{K}" + (f"_d{args.d}" if args.d != 64 and kind != "XGB_ctx" else "")
            if done(name, seed): print(f"skip {name} seed {seed}"); continue
            print(f"\n=== {name} | seed {seed} ===", flush=True)
            if kind in ("XGB_ctx", "XGB_ctxH"): run_xgb_ctx(K, seed, host=kind == "XGB_ctxH")
            else: run_connlite(K, seed, kind)

# ---------------- summary: ConnLite + packet-level bake-off on the same split ----------------
r = pd.read_csv(RES)
bo = DIR / "bakeoff" / "results.csv"
if bo.exists() and not args.quick: r = pd.concat([r, pd.read_csv(bo)], ignore_index=True)
g = r.groupby("model")
summ = pd.DataFrame({"seeds": g.seed.nunique(), "macro_f1": g.macro_f1.mean() * 100, "std": g.macro_f1.std() * 100,
                     "accuracy": g.accuracy.mean() * 100, "params": g.params.mean(), "size_kb": g.size_kb.mean(),
                     "cpu1_ms_per_packet": g.cpu1_single_ms.mean()}).sort_values("macro_f1", ascending=False).round(3)
summ.to_csv(OUT / "connlite_summary.csv"); print("\n" + summ.to_string())
pcs = {}
for m_ in summ.index:
    for src in [OUT, DIR / "bakeoff"]:
        fs = sorted(src.glob(f"perclass_{m_}_seed*.csv"))
        if fs: pcs[m_] = pd.concat([pd.read_csv(f, index_col=0)["f1-score"] for f in fs], axis=1).mean(1).reindex(CLASSES); break
pc = (pd.DataFrame(pcs) * 100).round(1); pc.to_csv(OUT / "connlite_perclass.csv"); print(pc.to_string())
if (OUT / "early_detection.csv").exists():
    print("\nearly detection (macro-F1 by packet position):\n" +
          (pd.read_csv(OUT / "early_detection.csv").groupby("model").mean(numeric_only=True).drop(columns="seed") * 100).round(1).to_string())
