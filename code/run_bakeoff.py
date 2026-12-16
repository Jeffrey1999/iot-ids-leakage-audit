"""Lightweight-model bake-off on the leak-free Edge-IIoTset v3 split.

Uses the exact arrays produced by:  run_attentivesecure_v3.py --features <set> --dump
Models:
  LightGBM, XGBoost            gradient-boosted trees (strongest tabular baselines)
  TabM_mini                    Gorishniy et al., ICLR 2025: MLP + parameter-efficient (BatchEnsemble-style)
                               ensembling of k members; only a per-member input scaling is member-specific
  Tiny_MLP                     F-64-64-C, ~10k params (edge / MCU class), trained on hard labels
  Tiny_MLP_KD                  same network, knowledge-distilled from XGBoost (same seed) soft labels
Every model: 3 seeds, macro/weighted metrics, per-class F1, model size, and 1-thread CPU latency.
Results go to <results>/bakeoff/ ; the summary also merges the v3 results.csv for one comparison table.

Usage (from this folder):
    ..\\.venv\\Scripts\\python.exe run_bakeoff.py --quick
    ..\\.venv\\Scripts\\python.exe run_bakeoff.py
"""
import os, time, json, copy, gc, argparse, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch, torch.nn as nn, torch.nn.functional as Fn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

HERE = Path(__file__).resolve().parent
ALL = ["XGBoost", "LightGBM", "Tiny_MLP", "Tiny_MLP_KD", "TabM_mini"]
ap = argparse.ArgumentParser()
ap.add_argument("--features", choices=["payload", "base"], default="payload")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--runs", nargs="+", default=ALL, choices=ALL)
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--cpu", action="store_true", help="never touch the GPU (workaround for GPU driver crashes)")
ap.add_argument("--xgb-gpu", action="store_true", help="train XGBoost on the GPU (default CPU: GPU+XGBoost load trips this PC's power supply)")
ap.add_argument("--split", choices=["random", "conn"], default="random")
ap.add_argument("--dir", default=None, help="folder holding split_cache.npz (e.g. TON_IoT_results); overrides --features/--split")
ap.add_argument("--max-trees", type=int, default=2000)
ap.add_argument("--train-cap", type=int, default=0,
                help="stratified cap on training rows (classes smaller than their share are kept whole); 0 = no cap")
args = ap.parse_args()

V3_DIR = Path(args.dir) if args.dir else HERE / (f"AttentiveSecure_v3_results_{args.features}" + ("_conn" if args.split == "conn" else ""))
if not V3_DIR.is_absolute(): V3_DIR = HERE / V3_DIR
OUT = V3_DIR / "bakeoff"
if args.quick: OUT = V3_DIR / "bakeoff_QUICK"
OUT.mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
XGB_DEV = "cuda" if (args.xgb_gpu and DEV.type == "cuda") else "cpu"
N_THREADS = int(os.environ.get("IDS_THREADS", "6"))   # limit CPU load (this PC powers off under sustained full load)
torch.set_num_threads(N_THREADS)

d = np.load(V3_DIR / "split_cache.npz", allow_pickle=True)
X_train, X_val, X_test = d["X_train"], d["X_val"], d["X_test"]
y_train, y_val, y_test = d["y_train"], d["y_val"], d["y_test"]
FEATURES, CLASSES = list(d["features"]), list(d["classes"])
SEEDS, MAX_EPOCHS, N_TREES = args.seeds, 30, args.max_trees
if args.train_cap and len(y_train) > args.train_cap:
    # water-filling: equal per-class budget, classes below it kept whole, leftover spread over larger classes
    rng0 = np.random.default_rng(12345)
    cnt = np.bincount(y_train); order = np.argsort(cnt); budget = args.train_cap; quota = np.zeros_like(cnt)
    for j, c in enumerate(order):
        share = budget // (len(order) - j); quota[c] = min(cnt[c], share); budget -= quota[c]
    keep = np.concatenate([rng0.choice(np.where(y_train == c)[0], quota[c], replace=False) for c in range(len(cnt))])
    keep.sort(); X_train, y_train = X_train[keep], y_train[keep]
    if OUT.name == "bakeoff": OUT = V3_DIR / f"bakeoff_cap{args.train_cap}"; OUT.mkdir(exist_ok=True)
    print(f"train capped to {len(y_train):,} rows (min class {quota.min()}, max class {quota.max()})", flush=True)
if args.quick:
    rng = np.random.default_rng(0)
    def sub(X, y, n):
        i = rng.choice(len(y), min(n, len(y)), replace=False); return X[i], y[i]
    X_train, y_train = sub(X_train, y_train, 70_000); X_val, y_val = sub(X_val, y_val, 10_000)
    X_test, y_test = sub(X_test, y_test, 20_000)
    SEEDS, MAX_EPOCHS, N_TREES = [0], 3, 100
C, F = len(CLASSES), X_train.shape[1]
print(f"train {X_train.shape} | val {X_val.shape} | test {X_test.shape} | classes {C} | device {DEV}", flush=True)

RES = OUT / "results.csv"
def done(name, seed):
    return RES.exists() and ((lambda r: ((r.model == name) & (r.seed == seed)).any())(pd.read_csv(RES)))

def cpu_latency(predict_one, predict_batch):
    X1, Xb = X_test[:1], X_test[:1024]
    def med(fn, x, reps):
        fn(x); ts = []
        for _ in range(reps):
            t = time.perf_counter(); fn(x); ts.append(time.perf_counter() - t)
        return float(np.median(ts) * 1000)
    return med(predict_one, X1, 200), med(predict_batch, Xb, 10) / 1024

def record(name, seed, y_pred, size_kb, n_params, train_s, lat, extra=None):
    p, r, f, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)
    row = dict(model=name, seed=seed, accuracy=accuracy_score(y_test, y_pred), macro_precision=p,
               macro_recall=r, macro_f1=f, weighted_f1=fw, params=n_params, size_kb=size_kb,
               train_seconds=train_s, cpu1_single_ms=lat[0], cpu1_batched_ms_per_sample=lat[1], **(extra or {}))
    pd.DataFrame([row]).to_csv(RES, mode="a", header=not RES.exists(), index=False)
    rep = classification_report(y_test, y_pred, labels=range(C), target_names=CLASSES, digits=4,
                                output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(OUT / f"perclass_{name}_seed{seed}.csv")
    np.save(OUT / f"cm_{name}_seed{seed}.npy", confusion_matrix(y_test, y_pred, labels=range(C)))
    np.save(OUT / f"pred_{name}_seed{seed}.npy", y_pred.astype(np.int16))
    print(f"  -> acc {row['accuracy']:.4f} | macro-F1 {f:.4f} | size {size_kb:.0f} KB | "
          f"CPU1 single {lat[0]:.3f} ms | {lat[1]*1000:.1f} us/sample batched", flush=True)

# ---------------- gradient-boosted trees ----------------
def run_xgb(seed):
    import xgboost as xgb
    m = xgb.XGBClassifier(n_estimators=N_TREES, learning_rate=0.1, max_depth=8, subsample=0.8,
                          colsample_bytree=0.8, tree_method="hist", device=XGB_DEV,
                          eval_metric="mlogloss", early_stopping_rounds=50, random_state=seed, n_jobs=N_THREADS)
    t0 = time.time(); m.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False); ts = time.time() - t0
    m.set_params(device="cpu", n_jobs=1)
    y_pred = m.predict(X_test)
    lat = cpu_latency(m.predict, m.predict)
    path = OUT / f"xgb_seed{seed}.ubj"; m.save_model(path)
    record("XGBoost", seed, y_pred, path.stat().st_size / 1024, 0, ts, lat, {"n_trees": m.best_iteration + 1})
    return m

def run_lgbm(seed):
    import lightgbm as lgb
    m = lgb.LGBMClassifier(n_estimators=N_TREES, learning_rate=0.1, num_leaves=63, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, random_state=seed, n_jobs=N_THREADS, verbose=-1)
    t0 = time.time()
    m.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(50, verbose=False)])
    ts = time.time() - t0
    m.set_params(n_jobs=1)
    y_pred = m.predict(X_test)
    lat = cpu_latency(m.predict, m.predict)
    path = OUT / f"lgbm_seed{seed}.txt"; m.booster_.save_model(path)
    record("LightGBM", seed, y_pred, path.stat().st_size / 1024, 0, ts, lat, {"n_trees": m.best_iteration_})

# ---------------- neural models ----------------
class TabMmini(nn.Module):
    """TabM-mini: x -> k copies scaled by per-member r_i -> shared MLP blocks -> per-member heads.
    Prediction = mean of the k members' probabilities."""
    def __init__(self, k=16, d=256, n_blocks=3, drop=0.1):
        super().__init__()
        self.k = k
        self.r = nn.Parameter(torch.ones(k, F) + 0.1 * torch.randn(k, F))
        layers, n_in = [], F
        for _ in range(n_blocks):
            layers += [nn.Linear(n_in, d), nn.ReLU(), nn.Dropout(drop)]; n_in = d
        self.mlp = nn.Sequential(*layers)
        self.head_W = nn.Parameter(torch.empty(k, d, C)); nn.init.xavier_uniform_(self.head_W)
        self.head_b = nn.Parameter(torch.zeros(k, C))
    def forward(self, x):                                  # returns (B, k, C) logits
        h = self.mlp(x.unsqueeze(1) * self.r)              # (B, k, d)
        return torch.einsum("bkd,kdc->bkc", h, self.head_W) + self.head_b
    def predict_proba(self, x):
        return Fn.softmax(self(x), -1).mean(1)

def tiny_mlp():
    return nn.Sequential(nn.Linear(F, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, C))

def n_params(m): return sum(p.numel() for p in m.parameters())

def fit_nn(model, loss_fn, soft_train=None, lr=1e-3, wd=1e-4, bs=1024):
    """AdamW + ReduceLROnPlateau(0.5, p=2) + early stopping on val loss (p=4, restore best) -- same protocol as v3."""
    model = model.to(DEV)
    Xtr, ytr = torch.from_numpy(X_train).to(DEV), torch.from_numpy(y_train).long().to(DEV)
    Xva, yva = torch.from_numpy(X_val).to(DEV), torch.from_numpy(y_val).long().to(DEV)
    Str = torch.from_numpy(soft_train).to(DEV) if soft_train is not None else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    best, best_state, wait, n = float("inf"), None, 0, len(Xtr)
    for ep in range(MAX_EPOCHS):
        model.train(); t0 = time.time(); perm = torch.randperm(n, device=DEV)
        for i in range(0, n, bs):
            b = perm[i:i+bs]
            loss = loss_fn(model(Xtr[b]), ytr[b], None if Str is None else Str[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = sum(loss_fn(model(Xva[i:i+8192]), yva[i:i+8192], None).item() * len(yva[i:i+8192])
                     for i in range(0, len(yva), 8192)) / len(yva)
        print(f"  epoch {ep+1:2d}/{MAX_EPOCHS} {time.time()-t0:5.1f}s - val_loss {vl:.5f} - lr {opt.param_groups[0]['lr']:.1e}", flush=True)
        sched.step(vl)
        if vl < best: best, wait, best_state = vl, 0, copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= 4: print("  early stopping"); break
    model.load_state_dict(best_state)
    return model, ep + 1

def ce(logits, y, _s): return Fn.cross_entropy(logits, y)
def tabm_loss(logits, y, _s):                              # mean CE over members (as in TabM)
    k = logits.shape[1]
    return Fn.cross_entropy(logits.reshape(-1, C), y.repeat_interleave(k))
def kd_loss(logits, y, soft, T=2.0, a=0.5):
    if soft is None: return Fn.cross_entropy(logits, y)    # validation: plain CE
    t = torch.clamp(soft, 1e-6, 1); t = t ** (1 / T); t = t / t.sum(1, keepdim=True)
    kl = Fn.kl_div(Fn.log_softmax(logits / T, -1), t, reduction="batchmean") * T * T
    return a * kl + (1 - a) * Fn.cross_entropy(logits, y)

def eval_nn(name, seed, model, train_s, epochs, proba_fn=None):
    model.eval()
    pf = proba_fn or (lambda x: model(x))
    with torch.no_grad():
        Xte = torch.from_numpy(X_test).to(DEV)
        y_pred = torch.cat([pf(Xte[i:i+8192]).argmax(-1) for i in range(0, len(Xte), 8192)]).cpu().numpy()
    mc = copy.deepcopy(model).cpu().float().eval()
    pfc = (lambda x: mc.predict_proba(x)) if proba_fn else (lambda x: mc(x))
    nthr = torch.get_num_threads(); torch.set_num_threads(1)
    with torch.inference_mode():
        f = lambda a: pfc(torch.from_numpy(a))
        lat = cpu_latency(f, f)
    torch.set_num_threads(nthr)
    torch.save(model.state_dict(), OUT / f"{name}_seed{seed}.pt")
    record(name, seed, y_pred, n_params(model) * 4 / 1024, n_params(model), train_s, lat, {"epochs": epochs})

# ---------------- main loop ----------------
for seed in SEEDS:
    teacher = None
    for name in args.runs:
        if done(name, seed): print(f"skip {name} seed {seed}"); continue
        print(f"\n=== {name} | seed {seed} ===", flush=True)
        np.random.seed(seed); torch.manual_seed(seed)
        if name == "XGBoost": teacher = run_xgb(seed)
        elif name == "LightGBM": run_lgbm(seed)
        elif name == "TabM_mini":
            t0 = time.time(); m, ep = fit_nn(TabMmini(), tabm_loss, lr=1e-3, wd=3e-4)
            eval_nn(name, seed, m, time.time() - t0, ep, proba_fn=m.predict_proba)
        elif name == "Tiny_MLP":
            t0 = time.time(); m, ep = fit_nn(tiny_mlp(), ce); eval_nn(name, seed, m, time.time() - t0, ep)
        elif name == "Tiny_MLP_KD":
            if teacher is None:                            # load XGBoost teacher of this seed
                import xgboost as xgb
                teacher = xgb.XGBClassifier(); teacher.load_model(OUT / f"xgb_seed{seed}.ubj")
            teacher.set_params(device=XGB_DEV, n_jobs=N_THREADS)
            soft = teacher.predict_proba(X_train).astype(np.float32)
            t0 = time.time(); m, ep = fit_nn(tiny_mlp(), kd_loss, soft_train=soft)
            eval_nn(name, seed, m, time.time() - t0, ep)
        gc.collect(); torch.cuda.empty_cache() if DEV.type == "cuda" else None

# ---------------- summary (bake-off + v3 results) ----------------
r = pd.read_csv(RES)
v3 = V3_DIR / ("results.csv" if not args.quick else "../" + V3_DIR.name + "_QUICK/results.csv")
if not args.quick and (V3_DIR / "results.csv").exists():
    r = pd.concat([pd.read_csv(V3_DIR / "results.csv").assign(source="v3"), r.assign(source="bakeoff")], ignore_index=True)
g = r.groupby("model")
summ = pd.DataFrame({
    "seeds": g.seed.nunique(),
    "macro_f1": g.macro_f1.mean() * 100, "macro_f1_std": g.macro_f1.std() * 100,
    "accuracy": g.accuracy.mean() * 100, "weighted_f1": g.weighted_f1.mean() * 100,
    "params": g.params.mean(),
    "size_kb": g.size_kb.mean() if "size_kb" in r else np.nan,
    "cpu1_single_ms": g.cpu1_single_ms.mean() if "cpu1_single_ms" in r else np.nan,
}).sort_values("macro_f1", ascending=False).round(3)
cpu_v3 = V3_DIR / "cpu_latency.csv"
if not args.quick and cpu_v3.exists():           # fill CPU latency of v3 models (fp32 variant)
    c = pd.read_csv(cpu_v3); c = c[c.variant.isin(["fp32", "fp64"])].drop_duplicates("model", keep="last").set_index("model")
    summ["cpu1_single_ms"] = summ["cpu1_single_ms"].fillna(c.single_ms)
    summ["size_kb"] = summ["size_kb"].fillna(summ["params"] * 4 / 1024)
summ.to_csv(OUT / "bakeoff_summary.csv")
print("\n" + summ.to_string())
print("\nSaved:", OUT)
