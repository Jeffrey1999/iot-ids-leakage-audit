# iot-ids-leakage-audit

Code, data splits and trained models for the paper

> **How Much of IoT Intrusion-Detection Accuracy Is Real? A Leakage Audit of Three Benchmarks and a 148 KB Streaming Connection-Context Detector**
> Jeffrey Asamoah, Department of Computer Science, Kwame Nkrumah University of Science and Technology (manuscript under review).

The repository contains:

- **Leakage audit** of Edge-IIoTset, TON_IoT and CICIoT2023. It covers four issues: empty-value spelling, identities and duplicates, the `IAT` timestamp feature, and connection leakage. Each is measured as a step-by-step "leak ladder".
- **Leak-free protocol.** It uses connection-grouped splits, duplicate control and a novel-vector test subset. The *label-continuity test* checks whether a context model is using a shortcut.
- **ConnLite**, a causal GRU detector of about 148 KB that classifies each packet or flow from the earlier records of its own connection.

The datasets are **not** included, because they are large and have their own licences. Download them from the official sources below.

---

## 1. Layout

```
iot-ids-leakage-audit/
├── code/                    all scripts (run them from inside code/)
│   └── EdgeIIo Dataset/     <- put DNN-EdgeIIoT-dataset.csv here
├── TON_IoT/                 <- put train_test_network.csv and Network_dataset_1..23.csv here
├── CICIOT23/CICIOT23/       <- put the CICIoT2023 train/ validation/ test/ folders here
├── splits/                  connection-grouped split definitions (row and block IDs)
├── weights/                 trained ConnLite weights (PyTorch state dicts, 3 seeds each)
└── results/                 the result CSVs behind every table in the paper
```

The scripts find the data through these relative paths. Each script writes its outputs into a results folder next to it, under `code/`.

## 2. Data (official downloads)

| Dataset | Where to get it | Files used |
|---|---|---|
| Edge-IIoTset (Ferrag et al., IEEE Access 2022) | https://ieee-dataport.org/documents/edge-iiotset-new-comprehensive-realistic-cyber-security-dataset-iot-and-iiot-applications (also on Kaggle) | `DNN-EdgeIIoT-dataset.csv` |
| TON_IoT (Moustafa, 2021) | https://research.unsw.edu.au/projects/toniot-datasets | Network dataset: `train_test_network.csv` and `Network_dataset_1.csv` ... `Network_dataset_23.csv` |
| CICIoT2023 (Neto et al., Sensors 2023) | https://www.unb.ca/cic/datasets/iotdataset-2023.html | The CSV release, split into `train/`, `validation/` and `test/` |

## 3. Environment

The scripts were tested with Python 3.13 on Windows 11 with one NVIDIA GPU (CUDA 12.6). A GPU is optional, since every script also runs on the CPU.

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## 4. Split definitions (`splits/`)

The Edge-IIoTset and TON_IoT splits group records by connection, so that no connection block appears in two splits. Re-running the prep scripts recreates these splits exactly, because the seeds are fixed. The files below let you check or reuse the splits without re-running anything.

| File | Contents |
|---|---|
| `edgeiiot_connection_split.npz` | `row_{train,val,test}` gives the 0-based row index in `DNN-EdgeIIoT-dataset.csv` (after the header). `block_*` gives the connection-block id and `label_*` the class index. `classes` lists the class names. |
| `toniot_full_connection_split.npz` | The same fields. Here `row_*` is the 0-based global row index over `Network_dataset_1.csv` ... `Network_dataset_23.csv` concatenated in numeric order. `novel_test` flags test rows whose feature vector does not occur in training. |

Load them with `np.load(path)`. In both files, no `block_*` value occurs in more than one split.

The CICIoT2023 split is the official train/validation/test split, de-duplicated by `prep_ciciot23.py`. The small TON_IoT split (`train_test_network.csv`) is a stratified random split with `random_state=42`, made in `prep_toniot.py`.

## 5. Reproducing the paper

Run every command from `code/`. Seeds 0, 1 and 2 are the defaults.

### Preprocessing

```
python run_attentivesecure_v3.py --features payload --split conn --dump   # Edge-IIoTset, connection split
python run_attentivesecure_v3.py --features payload --dump                # Edge-IIoTset, random split (leak ladder)
python prep_toniot.py                       # TON_IoT train_test_network.csv (leak-free version)
python prep_toniot_full.py                  # TON_IoT full network data, connection split (about 1 h, 32 GB RAM)
python prep_ciciot23.py                     # CICIoT2023, as distributed and cleaned
python make_host_ids.py                     # host-pair ids for the label-continuity test
```

`run_attentivesecure_v3.py` is the Edge-IIoTset pre-processing and baseline script. Despite its name, it is the one the paper uses.

### Tables

| Paper item | Command(s) | Output |
|---|---|---|
| Leak ladder (Table: leak ladder) | Edge: `python run_attentivesecure_v3.py --features base --runs Base_RandomForest Base_MLP`, then the same with `--features payload`, then `--features payload --split conn`. TON_IoT: `python leak_ablation_toniot.py`. CICIoT2023: `python audit_ciciot23.py`, then `python run_bakeoff.py --dir CICIoT23_results_asis --train-cap 1500000 --max-trees 1000 --runs XGBoost Tiny_MLP` and `python run_bakeoff.py --dir CICIoT23_results_clean --train-cap 1500000 --max-trees 1000` | `AttentiveSecure_v3_results_*/results.csv`, `TON_IoT_results/leak_ladder.csv`, `CICIoT23_results_*/bakeoff_cap1500000/` |
| Packet-level baselines (main tables) | `python run_bakeoff.py --split conn` (Edge) and `python run_bakeoff.py --dir TON_IoT_full_results` | `.../bakeoff/results.csv` |
| ConnLite and XGB-ctx (main tables) | `python run_connlite.py --dir AttentiveSecure_v3_results_payload_conn --Ks 16 1 --runs ConnLite ConnLiteKD XGB_ctx` and the same with `--dir TON_IoT_full_results` | `.../connlite/results.csv`, `connlite_summary.csv` |
| Context-length and width ablations | `python run_connlite.py --dir <dir> --Ks 1 4 8 16 32 --runs ConnLite`; `--Ks 16 --runs ConnLite --d 32` and `--d 128`; `--Ks 16 --runs ConnLiteMean ConnLiteCB` | same |
| Label-continuity test (host vs connection context) | `python run_connlite.py --dir <dir> --Ks 16 --runs ConnLiteH XGB_ctxH`, then `python context_shortcut_check.py` | `.../connlite/results.csv`, console output |
| Without `dst_port` (TON_IoT) | `python run_connlite.py --dir TON_IoT_full_results --Ks 16 1 --runs ConnLite ConnLiteKD XGB_ctx --drop-feat dst_port --tag _nodport` | `TON_IoT_full_results/connlite_nodport/` |
| Bootstrap confidence intervals | `python stats_bootstrap.py --B 2000` | `STATS_bootstrap.csv` |
| Latency and throughput | `python bench_latency.py` (run on an otherwise idle machine) | `LATENCY_quiet.csv` |
| Early detection figure, summary, all tables | `python final_results.py`, then `python make_paper_assets.py` | `FINAL_RESULTS.md`, `../paper/tables/*.tex`, `../paper/figs/*` |

Add `--xgb-gpu` to train XGBoost on the GPU, or `--cpu` to keep PyTorch off it. Add `--quick` for a smoke test on a small subset.

### Using the trained weights

`weights/<dataset>/<Model>_K<K>[_d<width>]_seed<s>.pt` are PyTorch `state_dict`s of the classes defined in `code/run_connlite.py`. Their width is 64 unless `_d<width>` says otherwise. The input is the pre-processed feature matrix produced by the prep step above.

### TON_IoT MITM counts

`logs/toniot_full_prep_log.txt` is the console output of `prep_toniot_full.py`.

- **Line 35** gives the raw class counts over `Network_dataset_1..23`, including **1,052 MITM flows**.
- **Line 41** gives **597**, the number of flows in connection blocks whose majority label is MITM. Some of those flows belong to other classes.
- **Line 76** gives the per-split counts (309 / 163 / 116), which add up to **588 MITM flows**.

`python code/count_mitm_blocks.py` needs only `splits/`, not the dataset, and prints:

```
MITM flows in MITM-majority blocks: 584
MITM flows in other blocks:         4
Total MITM flows:                   588
```

The remaining 464 raw MITM flows (1,052 − 588) are in blocks dominated by other classes that were not sampled.

## 6. Results

`results/` holds the CSV files behind every number in the paper, at the same relative paths the scripts write to. `results/FINAL_RESULTS.md` collects them in one summary.

## 7. Citation

If you use this code, please cite the paper (details will be added on publication) and this archive, using the Zenodo DOI shown on the repository page.

## Licence

The code is released under the MIT licence (see `LICENSE`). The datasets keep their original licences.
