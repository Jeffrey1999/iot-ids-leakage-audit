"""AttentiveSecure v3 on Edge-IIoTset (DNN-EdgeIIoT).

Changes vs v2 (run_attentivesecure_v2.py):
  * BUG FIX: categorical values are normalised before one-hot ("0" and "0.0" were separate columns).
  * --features payload (default): adds generic, testbed-independent payload/URI features
    (lengths, byte entropy, special-char counts, %-encoding, SQL/XSS/cmd-injection SYNTAX keywords).
    Page names / paths of the DVWA testbed are deliberately NOT used (shortcut-learning risk).
    --features base: v2 features + bug fix only (to attribute gains).
  * Same rows, same dedup, same shuffle and same stratified split as v2 -> results directly comparable.
  * New models: AttentiveSecure_v3 (periodic numerical embeddings [Gorishniy et al. 2022] + [CLS] token
    + SE + Transformer + focal loss) and Base_MLP_Focal (fairness: MLP with the same focal loss).

Usage (from this folder):
    ..\\.venv\\Scripts\\python.exe run_attentivesecure_v3.py --quick
    ..\\.venv\\Scripts\\python.exe run_attentivesecure_v3.py                      # payload features
    ..\\.venv\\Scripts\\python.exe run_attentivesecure_v3.py --features base
Finished (model, seed) pairs are skipped, so re-running resumes.
"""
import os, re, json, time, gc, argparse, copy, math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix)
from sklearn.ensemble import RandomForestClassifier

HERE = Path(__file__).resolve().parent
ALL_RUNS = ["AttentiveSecure_Lite", "AttentiveSecure_v3", "AttentiveSecure", "Base_MLP", "Base_MLP_Focal",
            "Base_RandomForest"]

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(HERE / "EdgeIIo Dataset" / "DNN-EdgeIIoT-dataset.csv"))
ap.add_argument("--features", choices=["payload", "base"], default="payload")
ap.add_argument("--results", default=None)
ap.add_argument("--quick", action="store_true")
ap.add_argument("--runs", nargs="+", default=ALL_RUNS, choices=ALL_RUNS)
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
ap.add_argument("--no-amp", action="store_true")
ap.add_argument("--dump", action="store_true", help="save the preprocessed split to <results>/split_cache.npz and exit")
ap.add_argument("--split", choices=["random", "conn"], default="random",
                help="random = per-packet stratified split (standard); conn = connection-grouped stratified split "
                     "(no connection appears in two of train/val/test)")
args = ap.parse_args()

DATA_PATH = args.data
RESULTS_DIR = args.results or str(HERE / (f"AttentiveSecure_v3_results_{args.features}" + ("_conn" if args.split == "conn" else "")))
CONN_CHUNK = 1000   # a connection longer than this is cut into blocks of consecutive packets (DDoS floods)
QUICK, SEEDS, RUNS = args.quick, args.seeds, args.runs
SPLIT_SEED, TEST_SIZE, VAL_SIZE = 42, 0.20, 0.10
D_TOKEN, N_HEADS, FF_DIM, N_BLOCKS, SE_RATIO, DROPOUT = 32, 4, 64, 2, 4, 0.1
N_FREQ, FREQ_SIGMA = 16, 0.5        # periodic embeddings (v3)
LITE_D, LITE_HEADS, LITE_FF, LITE_BLOCKS = 64, 4, 128, 2   # AttentiveSecure-Lite (protocol-group tokens)
GAMMA, ALPHA_POWER = 2.0, 0.5
BATCH_SIZE, MAX_EPOCHS, LR = 1024, 30, 1e-3
if QUICK:
    SEEDS, MAX_EPOCHS, QUICK_ROWS = [0], 3, 100_000
    RESULTS_DIR = RESULTS_DIR + "_QUICK"
os.makedirs(RESULTS_DIR, exist_ok=True)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEV.type == "cuda" and not args.no_amp
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
print("PyTorch", torch.__version__, "| device:", DEV, "| features:", args.features, flush=True)

# ===================== 1. Load and preprocess =====================
LABEL_COL = "Attack_type"
LEAKY_LABEL_COLS = ["Attack_label", "Attack_type"]
DROP_COLS = ["frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
             "http.file_data", "http.request.full_uri", "icmp.transmit_timestamp",
             "http.request.uri.query", "tcp.options", "tcp.payload", "tcp.srcport",
             "tcp.dstport", "udp.port", "mqtt.msg"]
CAT_COLS = ["http.request.method", "http.referer", "http.request.version", "dns.qry.name.len",
            "mqtt.conack.flags", "mqtt.protoname", "mqtt.topic"]
TEXT_SRC = ["tcp.payload", "http.request.full_uri", "http.request.uri.query", "http.file_data", "http.referer"]

# ---- generic payload features (no testbed page names / paths) ----
SPECIAL = {"quote": "'", "dquote": '"', "lt": "<", "gt": ">", "semicolon": ";", "lparen": "(",
           "rparen": ")", "percent": "%", "equals": "=", "amp": "&", "dash": "-", "hash": "#",
           "star": "*", "pipe": "|", "backtick": "`", "dollar": "$", "lbrace": "{", "slash": "/", "space": " "}
KW = {"sql": ["select", "union", "insert", "update ", "delete ", "drop ", "sleep(", "benchmark(", "or 1=1",
              "' or", "\" or", "--", "information_schema", "order by", "group by", "concat(", "char(", "0x"],
      "xss": ["<script", "</script", "alert(", "onerror", "onload", "onmouseover", "javascript:", "<img",
              "<svg", "<iframe", "document.cookie", "eval(", "prompt("],
      "cmd": ["../", "..\\", "/etc/passwd", "/bin/", "cmd=", "exec", "system(", "wget ", "curl ", "() {",
              "| ", "&&", "${"]}
PCT = re.compile(r"%[0-9a-f]{2}")
EMPTY = {"", "0", "0.0", "nan", "none"}
PL_NAMES = (["pl.len_payload", "pl.len_uri", "pl.len_query", "pl.len_filedata", "pl.len_referer",
             "pl.entropy", "pl.printable_frac", "pl.digit_frac", "pl.upper_frac", "pl.pct_enc",
             "pl.http_status", "pl.is_http_request"]
            + [f"pl.chr_{k}" for k in SPECIAL] + [f"pl.kw_{k}" for k in KW])

def _clean(v):
    v = str(v)
    return "" if v.strip().lower() in EMPTY else v

def payload_feats(row):
    hexp, uri, qry, fdata, ref = (_clean(v) for v in row)
    try:
        b = bytes.fromhex(hexp) if hexp else b""
    except ValueError:
        b = hexp.encode("latin-1", "ignore")
    ptxt = b.decode("latin-1")
    # the URI path names the testbed page -> use only its query part; never the path itself
    uri_q = uri.split("?", 1)[1] if "?" in uri else ""
    # same for the HTTP request line inside the payload: drop the request path, keep query + rest
    m = re.match(r"^(GET|POST|PUT|HEAD|OPTIONS|TRACE|DELETE|PATCH|CONNECT) (\S+)", ptxt)
    if m:
        path = m.group(2)
        ptxt = ptxt[:m.start(2)] + (path.split("?", 1)[1] if "?" in path else "") + ptxt[m.end(2):]
    text = " ".join([ptxt, uri_q, qry, fdata, ref]).lower()
    if b:
        cnt = np.bincount(np.frombuffer(b, dtype=np.uint8), minlength=256) / len(b)
        nz = cnt[cnt > 0]; ent = float(-(nz * np.log2(nz)).sum())
        pr = sum(32 <= x < 127 or x in (9, 10, 13) for x in b) / len(b)
    else:
        ent, pr = 0.0, 0.0
    n = max(len(text), 1)
    st = re.match(r"^http/1\.[01] (\d{3})", ptxt.lower())
    out = [len(b), len(uri), len(qry), len(fdata), len(ref), ent, pr,
           sum(c.isdigit() for c in text) / n, sum(c.isupper() for c in ptxt) / max(len(ptxt), 1),
           len(PCT.findall(text)), float(st.group(1)) if st else 0.0, float(m is not None)]
    out += [text.count(ch) for ch in SPECIAL.values()]
    out += [sum(text.count(k) for k in kws) for kws in KW.values()]
    return out

def norm_cat(v):
    """'0', '0.0', 0.0 -> '0'; '1.0' -> '1'; strings unchanged (bug fix vs v2)."""
    s = str(v).strip()
    try:
        f = float(s)
        return str(int(f)) if f.is_integer() else s
    except ValueError:
        return s

t_load = time.time()
df = pd.read_csv(DATA_PATH, low_memory=False)
print("Raw shape:", df.shape, f"({time.time()-t_load:.0f}s)", flush=True)
raw_counts = df[LABEL_COL].value_counts()

# identical row filtering / dedup / shuffle to v2 (dedup on the v2 kept columns)
df["_row"] = np.arange(len(df))                     # original file order (= capture order within each class)
df = df.dropna(axis=0, how="any")
# connection id: unordered (ip, port) pair + udp port; long connections cut into blocks of CONN_CHUNK packets
_a, _b = df["ip.src_host"].astype(str), df["ip.dst_host"].astype(str)
_sp, _dp = df["tcp.srcport"].astype(str), df["tcp.dstport"].astype(str)
_k = pd.Series(np.where(_a < _b, _a + "|" + _sp + "|" + _b + "|" + _dp, _b + "|" + _dp + "|" + _a + "|" + _sp),
               index=df.index) + "|" + df["udp.port"].astype(str)
_blk = df.assign(_k=_k).sort_values("_row").groupby("_k").cumcount() // CONN_CHUNK
df["_grp"] = pd.factorize(_k + "#" + _blk.reindex(df.index).astype(str))[0]
del _a, _b, _sp, _dp, _k, _blk
kept_cols = [c for c in df.columns if c not in DROP_COLS and c not in ("_row", "_grp")]
n_before = len(df)
df = df.drop_duplicates(subset=kept_cols, keep="first")
print(f"Removed {n_before - len(df):,} duplicate rows -> {len(df):,} rows", flush=True)
df = df.sample(frac=1.0, random_state=SPLIT_SEED).reset_index(drop=True)

if QUICK and len(df) > QUICK_ROWS:
    keep = []
    for _, g_idx in df.groupby(LABEL_COL).groups.items():
        k = min(len(g_idx), max(300, int(QUICK_ROWS * len(g_idx) / len(df))))
        keep.extend(np.random.default_rng(SPLIT_SEED).choice(np.asarray(g_idx), k, replace=False))
    df = df.loc[sorted(keep)].reset_index(drop=True)
    print("QUICK mode sample:", df.shape)

PL = None
if args.features == "payload":
    t0 = time.time()
    src = df[TEXT_SRC].astype(str)
    uniq = src.drop_duplicates()
    vals = np.array([payload_feats(r) for r in uniq.itertuples(index=False, name=None)], dtype=np.float32)
    feat_u = pd.DataFrame(vals, columns=PL_NAMES, index=uniq.index)
    key = pd.util.hash_pandas_object(src, index=False)
    feat_u.index = key.loc[uniq.index].values
    PL = feat_u.loc[key.values].reset_index(drop=True)
    PL = np.log1p(PL.clip(lower=0))           # heavy-tailed counts
    print(f"payload features: {PL.shape[1]} from {len(uniq):,} unique payload combos ({time.time()-t0:.0f}s)", flush=True)

y_raw = df[LABEL_COL].astype(str).values
GRP, ROW = df["_grp"].values, df["_row"].values
X_df = df[[c for c in kept_cols if c not in LEAKY_LABEL_COLS]].copy()
del df; gc.collect()

cat_present = [c for c in CAT_COLS if c in X_df.columns]
for c in cat_present:
    X_df[c] = X_df[c].map(norm_cat)
X_df = pd.get_dummies(X_df, columns=cat_present, dtype=np.float32)
for c in X_df.columns:
    if not pd.api.types.is_numeric_dtype(X_df[c]):
        conv = pd.to_numeric(X_df[c], errors="coerce")
        if conv.isna().mean() > 0.01:
            print(f"  dropping non-numeric column {c}")
            X_df = X_df.drop(columns=[c])
        else:
            X_df[c] = conv.fillna(0)
X_df = X_df.astype(np.float32)
if PL is not None:
    X_df = pd.concat([X_df, PL.astype(np.float32)], axis=1)
const = [c for c in X_df.columns if X_df[c].nunique() <= 1]
X_df = X_df.drop(columns=const)

assert not any(c.lower().startswith("attack") for c in X_df.columns), "Label column leaked into features!"
_oh = [c for c in X_df.columns if any(c.startswith(p + "_") for p in cat_present)]
assert len({c.rsplit("_", 1)[0] + "_" + norm_cat(c.rsplit("_", 1)[1]) for c in _oh}) == len(_oh), \
    "duplicate one-hot categories remain (e.g. '_0' and '_0.0')"

FEATURES = list(X_df.columns)
le = LabelEncoder()
y = le.fit_transform(y_raw)
CLASSES = list(le.classes_)
C, F = len(CLASSES), len(FEATURES)
print(f"Features: {F} ({sum(f.startswith('pl.') for f in FEATURES)} payload) | Classes: {C}", flush=True)

idx = np.arange(len(y))
if args.split == "random":
    idx_trval, idx_test = train_test_split(idx, test_size=TEST_SIZE, stratify=y, random_state=SPLIT_SEED)
    idx_train, idx_val = train_test_split(idx_trval, test_size=VAL_SIZE / (1 - TEST_SIZE),
                                          stratify=y[idx_trval], random_state=SPLIT_SEED)
else:
    # stratified split at the level of connection blocks (each block labelled by its majority class);
    # blocks hold <= CONN_CHUNK packets, so packet-level class proportions stay close to the targets
    # size-aware: per majority class, shuffle its blocks and fill test, then val, up to the target share of
    # that class's PACKETS (blocks are kept whole); a block is never split across train/val/test
    t0 = time.time()
    gdf = pd.DataFrame({"g": GRP, "y": y})
    g_stat = gdf.groupby("g")["y"].agg(lab=lambda s: s.value_counts().index[0], n="size")
    rng_s = np.random.default_rng(SPLIT_SEED)
    side = pd.Series(0, index=g_stat.index)
    for lab, part in g_stat.groupby("lab"):
        order = part.index.values[rng_s.permutation(len(part))]
        cum = np.cumsum(part.loc[order, "n"].values); tot = cum[-1]
        # a block goes to test while the packets assigned BEFORE it are below the target (so >=1 block each)
        prev = np.concatenate([[0], cum[:-1]])
        to_test = prev < TEST_SIZE * tot
        to_val = (~to_test) & (prev < (TEST_SIZE + VAL_SIZE) * tot)
        side.loc[order[to_test]] = 2; side.loc[order[to_val]] = 1
    s = side.loc[GRP].values
    idx_train, idx_val, idx_test = idx[s == 0], idx[s == 1], idx[s == 2]
    assert not (set(GRP[idx_train]) & set(GRP[idx_test])) and not (set(GRP[idx_val]) & set(GRP[idx_test]))
    print(f"connection-grouped split: {len(set(GRP)):,} groups ({time.time()-t0:.0f}s) | "
          f"test {len(idx_test)/len(idx)*100:.1f}% val {len(idx_val)/len(idx)*100:.1f}%", flush=True)
X_all = X_df.values
del X_df; gc.collect()
scaler = RobustScaler().fit(X_all[idx_train])
def prep(i): return np.clip(scaler.transform(X_all[i]), -10, 10).astype(np.float32)
X_train, X_val, X_test = prep(idx_train), prep(idx_val), prep(idx_test)
y_train, y_val, y_test = y[idx_train], y[idx_val], y[idx_test]
del X_all; gc.collect()

counts = pd.DataFrame({
    "Raw": raw_counts.reindex(CLASSES).fillna(0).astype(int),
    "After dedup": pd.Series(y_raw).value_counts().reindex(CLASSES).astype(int),
    "Train": np.bincount(y_train, minlength=C), "Val": np.bincount(y_val, minlength=C),
    "Test": np.bincount(y_test, minlength=C)}, index=CLASSES)
counts.loc["Total"] = counts.sum()
counts.to_csv(f"{RESULTS_DIR}/dataset_counts.csv")
json.dump({"features": FEATURES, "classes": CLASSES, "feature_set": args.features},
          open(f"{RESULTS_DIR}/meta.json", "w"), indent=1)
print(counts, flush=True)

if args.dump:
    np.savez(f"{RESULTS_DIR}/split_cache.npz", X_train=X_train, X_val=X_val, X_test=X_test,
             y_train=y_train, y_val=y_val, y_test=y_test,
             grp_train=GRP[idx_train], grp_val=GRP[idx_val], grp_test=GRP[idx_test],
             row_train=ROW[idx_train], row_val=ROW[idx_val], row_test=ROW[idx_test],
             features=np.array(FEATURES, dtype=object), classes=np.array(CLASSES, dtype=object))
    print("saved", f"{RESULTS_DIR}/split_cache.npz"); raise SystemExit(0)

# ===================== 2. Models =====================
class FeatureTokenizer(nn.Module):
    """v2 tokenizer: t_j = x_j * W_j + b_j."""
    def __init__(self, n_features, d):
        super().__init__()
        self.W = nn.Parameter(torch.empty(n_features, d)); nn.init.xavier_uniform_(self.W)
        self.b = nn.Parameter(torch.zeros(n_features, d))
    def forward(self, x):
        return x.unsqueeze(-1) * self.W + self.b

class PeriodicTokenizer(nn.Module):
    """Periodic (PLR) numerical embeddings, Gorishniy et al. 2022:
    t_j = ReLU( Linear_j( [cos(2*pi*c_j*x_j), sin(2*pi*c_j*x_j)] ) ), c_j learned (k freqs per feature)."""
    def __init__(self, n_features, d, k=N_FREQ, sigma=FREQ_SIGMA):
        super().__init__()
        self.c = nn.Parameter(torch.randn(n_features, k) * sigma)
        self.W = nn.Parameter(torch.empty(n_features, 2 * k, d)); nn.init.xavier_uniform_(self.W)
        self.b = nn.Parameter(torch.zeros(n_features, d))
    def forward(self, x):                                   # (B, F) -> (B, F, d)
        v = 2 * math.pi * self.c * x.unsqueeze(-1)          # (B, F, k)
        v = torch.cat([torch.cos(v), torch.sin(v)], -1)     # (B, F, 2k)
        return torch.relu(torch.einsum("bfk,fkd->bfd", v, self.W) + self.b)

class FeatureSE(nn.Module):
    def __init__(self, n_features, ratio):
        super().__init__()
        self.fc1 = nn.Linear(n_features, max(1, n_features // ratio))
        self.fc2 = nn.Linear(max(1, n_features // ratio), n_features)
    def forward(self, t, return_weights=False):
        w = torch.sigmoid(self.fc2(torch.relu(self.fc1(t.mean(-1)))))
        out = t * w.unsqueeze(-1)
        return (out, w) if return_weights else out

class TransformerBlock(nn.Module):
    def __init__(self, d, heads, ff, rate):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, dropout=rate, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(rate), nn.Linear(ff, d))
        self.ln1, self.ln2 = nn.LayerNorm(d, eps=1e-6), nn.LayerNorm(d, eps=1e-6)
        self.drop = nn.Dropout(rate)
    def forward(self, x):
        h = self.ln1(x)
        x = x + self.drop(self.att(h, h, h, need_weights=False)[0])
        return x + self.drop(self.ffn(self.ln2(x)))

def Head(n_in):
    return nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(64, C))

# ---- protocol-group tokens for AttentiveSecure-Lite ----
def protocol_group(f):
    if f.startswith("pl.kw_"): return "PAYLOAD_KEYWORDS"
    if f.startswith("pl.chr_"): return "PAYLOAD_CHARS"
    if f.startswith("pl."): return "PAYLOAD_STATS"
    if f.startswith(("tcp.connection.", "tcp.flags")): return "TCP_FLAGS"
    for p, g in (("arp.", "ARP"), ("icmp.", "ICMP"), ("http.", "HTTP"), ("tcp.", "TCP_STREAM"),
                 ("udp.", "UDP"), ("dns.", "DNS"), ("mqtt.", "MQTT"), ("mbtcp.", "MODBUS")):
        if f.startswith(p): return g
    return "OTHER"
GROUP_OF = [protocol_group(f) for f in FEATURES]
GROUPS = list(dict.fromkeys(GROUP_OF))
G = len(GROUPS)
print(f"Lite protocol tokens ({G}):", {g: GROUP_OF.count(g) for g in GROUPS})

class GroupTokenizer(nn.Module):
    """One token per protocol group: t_g = W2_g GELU(W1_g x_g + b1_g) + b2_g (x_g = that group's features).
    Implemented with a block mask so all groups are embedded in two einsums."""
    def __init__(self, d):
        super().__init__()
        mask = torch.zeros(F, G)
        for j, g in enumerate(GROUP_OF): mask[j, GROUPS.index(g)] = 1
        self.register_buffer("mask", mask.unsqueeze(-1))                 # (F, G, 1)
        self.W1 = nn.Parameter(torch.empty(F, G, d)); nn.init.xavier_uniform_(self.W1)
        self.b1 = nn.Parameter(torch.zeros(G, d))
        self.W2 = nn.Parameter(torch.empty(G, d, d)); nn.init.xavier_uniform_(self.W2)
        self.b2 = nn.Parameter(torch.zeros(G, d))
    def forward(self, x):                                                  # (B, F) -> (B, G, d)
        h = Fn.gelu(torch.einsum("bf,fgd->bgd", x, self.W1 * self.mask) + self.b1)
        return torch.einsum("bgd,gde->bge", h, self.W2) + self.b2

class AttentiveSecureLite(nn.Module):
    """Protocol-group tokens + group-level SE + Transformer over G (~12) tokens + [CLS] readout."""
    def __init__(self):
        super().__init__()
        self.tokenizer = GroupTokenizer(LITE_D)
        self.feature_se = FeatureSE(G, 2)
        self.cls = nn.Parameter(torch.zeros(1, 1, LITE_D)); nn.init.normal_(self.cls, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(LITE_D, LITE_HEADS, LITE_FF, DROPOUT) for _ in range(LITE_BLOCKS)])
        self.ln = nn.LayerNorm(LITE_D, eps=1e-6)
        self.head = Head(LITE_D)
    def forward(self, x):
        t = self.feature_se(self.tokenizer(x))
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1)
        for b in self.blocks: t = b(t)
        return self.head(self.ln(t)[:, 0])

class AttentiveSecureNet(nn.Module):
    """v3=True: periodic tokenizer + [CLS] readout; v3=False: exact v2 AttentiveSecure."""
    def __init__(self, v3):
        super().__init__()
        self.v3 = v3
        self.tokenizer = PeriodicTokenizer(F, D_TOKEN) if v3 else FeatureTokenizer(F, D_TOKEN)
        self.feature_se = FeatureSE(F, SE_RATIO)
        if v3:
            self.cls = nn.Parameter(torch.zeros(1, 1, D_TOKEN)); nn.init.normal_(self.cls, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(D_TOKEN, N_HEADS, FF_DIM, DROPOUT) for _ in range(N_BLOCKS)])
        self.ln = nn.LayerNorm(D_TOKEN, eps=1e-6)
        self.head = Head(D_TOKEN)
    def forward(self, x):
        t = self.feature_se(self.tokenizer(x))
        if self.v3:
            t = torch.cat([self.cls.expand(len(t), -1, -1), t], 1)
        for b in self.blocks: t = b(t)
        t = self.ln(t)
        return self.head(t[:, 0] if self.v3 else t.mean(1))

def build(name):
    if name == "AttentiveSecure_Lite": m = AttentiveSecureLite()
    elif name == "AttentiveSecure_v3": m = AttentiveSecureNet(v3=True)
    elif name == "AttentiveSecure": m = AttentiveSecureNet(v3=False)
    elif name in ("Base_MLP", "Base_MLP_Focal"):
        m = nn.Sequential(nn.Linear(F, 256), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(256, 128), nn.ReLU(), Head(128))
    else: raise ValueError(name)
    for mod in m.modules():
        if isinstance(mod, (nn.Linear, nn.Conv1d)):
            nn.init.xavier_uniform_(mod.weight)
            if mod.bias is not None: nn.init.zeros_(mod.bias)
    return m

def count_params(m): return sum(p.numel() for p in m.parameters())

n_c = np.bincount(y_train, minlength=C).astype(np.float64)
ALPHA = (1.0 / n_c) ** ALPHA_POWER
ALPHA = (ALPHA / ALPHA.mean()).astype(np.float32)
ALPHA_T = torch.tensor(ALPHA, device=DEV)

def focal_loss(logits, yt):
    logp_t = Fn.log_softmax(logits.float(), -1).gather(1, yt[:, None]).squeeze(1)
    return (-ALPHA_T[yt] * (1 - logp_t.exp()).pow(GAMMA) * logp_t).mean()

def loss_for(name):
    if name == "Base_MLP":
        return lambda logits, yt: Fn.cross_entropy(logits.float(), yt)
    return focal_loss

for n in RUNS:
    if n != "Base_RandomForest":
        print(f"{n:20s} params = {count_params(build(n)):,}")

# ===================== 3. Train and evaluate (resumable) =====================
RES_CSV = f"{RESULTS_DIR}/results.csv"
Xtr_g, ytr_g = torch.from_numpy(X_train).to(DEV), torch.from_numpy(y_train).long().to(DEV)
Xva_g, yva_g = torch.from_numpy(X_val).to(DEV), torch.from_numpy(y_val).long().to(DEV)
Xte_g = torch.from_numpy(X_test).to(DEV)

def done(name, seed):
    if not os.path.exists(RES_CSV): return False
    r = pd.read_csv(RES_CSV)
    return ((r.model == name) & (r.seed == seed)).any()

def sync():
    if DEV.type == "cuda": torch.cuda.synchronize()

def latency(predict_fn, X):
    predict_fn(X[:2048]); sync()
    t = time.perf_counter(); predict_fn(X[:20000]); sync()
    batch_ms = (time.perf_counter() - t) / min(20000, len(X)) * 1000
    one = X[:1]; ts = []
    for _ in range(50):
        t = time.perf_counter(); predict_fn(one); sync(); ts.append(time.perf_counter() - t)
    return batch_ms, float(np.median(ts) * 1000)

def record(name, seed, y_pred, n_params, epochs, train_s, lat, history=None):
    p, r, f, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted", zero_division=0)
    row = dict(model=name, seed=seed, accuracy=accuracy_score(y_test, y_pred),
               macro_precision=p, macro_recall=r, macro_f1=f,
               weighted_precision=pw, weighted_recall=rw, weighted_f1=fw,
               params=n_params, epochs=epochs, train_seconds=train_s,
               ms_per_sample_batched=lat[0], ms_single_sample=lat[1])
    pd.DataFrame([row]).to_csv(RES_CSV, mode="a", header=not os.path.exists(RES_CSV), index=False)
    rep = classification_report(y_test, y_pred, labels=range(C), target_names=CLASSES, digits=4,
                                output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(f"{RESULTS_DIR}/perclass_{name}_seed{seed}.csv")
    np.save(f"{RESULTS_DIR}/cm_{name}_seed{seed}.npy", confusion_matrix(y_test, y_pred, labels=range(C)))
    np.save(f"{RESULTS_DIR}/pred_{name}_seed{seed}.npy", y_pred.astype(np.int8))
    if history is not None:
        json.dump(history, open(f"{RESULTS_DIR}/history_{name}_seed{seed}.json", "w"))
    print(f"  -> acc {row['accuracy']:.4f} | macro-F1 {row['macro_f1']:.4f} | weighted-F1 {row['weighted_f1']:.4f}", flush=True)

def autocast():
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_AMP)

CPU_CSV = f"{RESULTS_DIR}/cpu_latency.csv"
def cpu_benchmark(name, model=None, rf=None):
    """Edge-style latency on the CPU: 1 thread, single packet (median of 200) and batch of 1024.
    Neural models also in dynamic int8 (Linear layers) if the PyTorch build supports it."""
    X1, Xb = X_test[:1], X_test[:1024]
    def timeit(fn, x, reps):
        fn(x); ts = []
        for _ in range(reps):
            t = time.perf_counter(); fn(x); ts.append(time.perf_counter() - t)
        return float(np.median(ts) * 1000)
    rows = []
    n_thr = torch.get_num_threads(); torch.set_num_threads(1)
    try:
        if rf is not None:
            rf.set_params(n_jobs=1)
            rows.append(dict(model=name, variant="fp64", single_ms=timeit(rf.predict, X1, 50),
                             batch1024_ms_per_sample=timeit(rf.predict, Xb, 5) / 1024))
        else:
            m = copy.deepcopy(model).float().cpu().eval()
            variants = [("fp32", m)]
            try:
                from torch.ao.quantization import quantize_dynamic
                variants.append(("int8_dynamic", quantize_dynamic(copy.deepcopy(m), {nn.Linear}, dtype=torch.qint8)))
            except Exception as e:
                print("  (int8 quantisation unavailable:", type(e).__name__, ")")
            for tag, mm in variants:
                with torch.inference_mode():
                    f = lambda a: mm(torch.from_numpy(a))
                    rows.append(dict(model=name, variant=tag, single_ms=timeit(f, X1, 200),
                                     batch1024_ms_per_sample=timeit(f, Xb, 10) / 1024,
                                     params=count_params(m)))
    finally:
        torch.set_num_threads(n_thr)
    pd.DataFrame(rows).to_csv(CPU_CSV, mode="a", header=not os.path.exists(CPU_CSV), index=False)
    for r in rows:
        print(f"  CPU[{r['variant']}] single {r['single_ms']:.3f} ms | batched {r['batch1024_ms_per_sample']*1000:.1f} us/sample")

@torch.no_grad()
def predict_logits(model, X, bs=4096):
    model.eval()
    if not torch.is_tensor(X): X = torch.from_numpy(X).to(DEV)
    with autocast():
        return torch.cat([model(X[i:i+bs]).float() for i in range(0, len(X), bs)])

@torch.no_grad()
def evaluate(model, X, yt, loss_fn, bs=4096):
    lg = predict_logits(model, X, bs)
    return loss_fn(lg, yt).item(), (lg.argmax(1) == yt).float().mean().item()

def fit(model, loss_fn):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    hist = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": [], "lr": []}
    best, best_state, wait = float("inf"), None, 0
    n = len(Xtr_g)
    for ep in range(MAX_EPOCHS):
        model.train(); t0 = time.time()
        perm = torch.randperm(n, device=DEV)
        tot_loss = torch.zeros((), device=DEV); tot_corr = torch.zeros((), device=DEV)
        for i in range(0, n, BATCH_SIZE):
            b = perm[i:i+BATCH_SIZE]; xb, yb = Xtr_g[b], ytr_g[b]
            with autocast():
                logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot_loss += loss.detach() * len(b); tot_corr += (logits.argmax(1) == yb).sum()
        vl, va = evaluate(model, Xva_g, yva_g, loss_fn)
        tl, ta = (tot_loss / n).item(), (tot_corr / n).item()
        lr = opt.param_groups[0]["lr"]
        for k, v in zip(hist, (tl, ta, vl, va, lr)): hist[k].append(v)
        print(f"  epoch {ep+1:2d}/{MAX_EPOCHS} {time.time()-t0:5.1f}s - loss {tl:.5f} - acc {ta:.4f}"
              f" - val_loss {vl:.5f} - val_acc {va:.4f} - lr {lr:.1e}", flush=True)
        sched.step(vl)
        if vl < best:
            best, wait = vl, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= 4:
                print("  early stopping"); break
    model.load_state_dict(best_state)
    return hist

for seed in SEEDS:
    for name in RUNS:
        if done(name, seed):
            print(f"skip {name} seed {seed} (already done)"); continue
        print(f"\n=== {name} | seed {seed} ===", flush=True)
        np.random.seed(seed); torch.manual_seed(seed)
        if name == "Base_RandomForest":
            rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed)
            t0 = time.time(); rf.fit(X_train, y_train); train_s = time.time() - t0
            y_pred = rf.predict(X_test)
            lat = latency(rf.predict, X_test)
            record(name, seed, y_pred, n_params=0, epochs=0, train_s=train_s, lat=lat)
            if seed == SEEDS[0]:
                pd.DataFrame({"feature": FEATURES, "rf_importance": rf.feature_importances_})\
                  .sort_values("rf_importance", ascending=False).to_csv(f"{RESULTS_DIR}/rf_feature_importance.csv", index=False)
                cpu_benchmark(name, rf=rf)
            del rf; gc.collect(); continue
        model = build(name).to(DEV)
        t0 = time.time()
        hist = fit(model, loss_for(name))
        train_s = time.time() - t0
        y_pred = predict_logits(model, Xte_g).argmax(1).cpu().numpy()
        lat = latency(lambda a: predict_logits(model, a), Xte_g)
        record(name, seed, y_pred, count_params(model), len(hist["loss"]), train_s, lat, hist)
        if seed == SEEDS[0]:
            torch.save(model.state_dict(), f"{RESULTS_DIR}/{name}_seed{seed}.pt")
            cpu_benchmark(name, model=model)
        del model; gc.collect()
        if DEV.type == "cuda": torch.cuda.empty_cache()

# ===================== 4. Summary tables =====================
res = pd.read_csv(RES_CSV)
metrics = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
agg = res.groupby("model")[metrics].agg(["mean", "std"])
order = [m for m in ALL_RUNS if m in agg.index]
fmt = pd.DataFrame(index=order)
for m in metrics:
    fmt[m] = [f"{100*agg.loc[i,(m,'mean')]:.2f} ± {100*(0 if np.isnan(agg.loc[i,(m,'std')]) else agg.loc[i,(m,'std')]):.2f}" for i in order]
eff = res.groupby("model")[["params", "ms_per_sample_batched", "ms_single_sample", "train_seconds", "epochs"]].mean().reindex(order)
summary = fmt.join(eff.round(4))
summary.to_csv(f"{RESULTS_DIR}/summary_table.csv", encoding="utf-8-sig")
print("\n" + summary.to_string())

pc = {}
for name in order:
    fs = [pd.read_csv(f"{RESULTS_DIR}/perclass_{name}_seed{s}.csv", index_col=0)["f1-score"]
          for s in res[res.model == name].seed]
    pc[name] = pd.concat(fs, axis=1).mean(axis=1).reindex(CLASSES)
perclass = (pd.DataFrame(pc) * 100).round(2)
perclass.insert(0, "Test support", np.bincount(y_test, minlength=C))
perclass.to_csv(f"{RESULTS_DIR}/perclass_f1_table.csv")
print(perclass.to_string())

# per-class SE weights of the v3 model (interpretability)
s0 = SEEDS[0]
wpath = f"{RESULTS_DIR}/AttentiveSecure_v3_seed{s0}.pt"
if os.path.exists(wpath):
    m = build("AttentiveSecure_v3").to(DEV); m.load_state_dict(torch.load(wpath, map_location=DEV)); m.eval()
    w_all = []
    with torch.no_grad():
        for i in range(0, min(len(Xte_g), 50000), 4096):
            _, w = m.feature_se(m.tokenizer(Xte_g[i:i+4096]), return_weights=True); w_all.append(w.cpu().numpy())
    w_all = np.concatenate(w_all); yt = y_test[:len(w_all)]
    pd.DataFrame({"feature": FEATURES, "mean_SE_weight": w_all.mean(0)}).sort_values("mean_SE_weight", ascending=False)\
      .to_csv(f"{RESULTS_DIR}/se_feature_weights.csv", index=False)
    pd.DataFrame({CLASSES[c]: w_all[yt == c].mean(0) for c in range(C) if (yt == c).any()}, index=FEATURES)\
      .to_csv(f"{RESULTS_DIR}/se_weights_per_class.csv")
# per-class protocol-group SE weights of the Lite model (interpretability: which protocol drives each class)
wpath = f"{RESULTS_DIR}/AttentiveSecure_Lite_seed{s0}.pt"
if os.path.exists(wpath):
    m = build("AttentiveSecure_Lite").to(DEV); m.load_state_dict(torch.load(wpath, map_location=DEV)); m.eval()
    w_all = []
    with torch.no_grad():
        for i in range(0, len(Xte_g), 8192):
            _, w = m.feature_se(m.tokenizer(Xte_g[i:i+8192]), return_weights=True); w_all.append(w.cpu().numpy())
    w_all = np.concatenate(w_all)
    pd.DataFrame({CLASSES[c]: w_all[y_test == c].mean(0) for c in range(C)}, index=GROUPS).round(4)\
      .to_csv(f"{RESULTS_DIR}/lite_protocol_weights_per_class.csv")
if os.path.exists(CPU_CSV):
    print("\nCPU latency (1 thread):\n" + pd.read_csv(CPU_CSV).drop_duplicates(["model", "variant"], keep="last").to_string(index=False))
print("\nAll outputs saved in:", RESULTS_DIR)
