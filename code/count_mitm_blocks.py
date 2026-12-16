"""Count TON_IoT MITM flows by the majority label of their connection block.

Reproduces the MITM numbers in the paper (Protocol section and limitation (ii)):
584 of the 588 MITM flows in the connection-grouped split lie in MITM-majority blocks.
The raw count (1,052 MITM flows in Network_dataset_1..23) is in logs/toniot_full_prep_log.txt.
Needs only splits/toniot_full_connection_split.npz, not the dataset.

Run from the repository root or from code/:  python code/count_mitm_blocks.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

SPLIT = Path(__file__).resolve().parent.parent / "splits" / "toniot_full_connection_split.npz"
z = np.load(SPLIT)
cl = list(z["classes"])
d = pd.DataFrame({"b": np.r_[z["block_train"], z["block_val"], z["block_test"]],
                  "y": np.r_[z["label_train"], z["label_val"], z["label_test"]]})
d["m"] = d.b.map(d.groupby("b")["y"].agg(lambda s: s.value_counts().index[0]))  # block majority label
k = cl.index("mitm")
print("MITM flows in MITM-majority blocks:", ((d.m == k) & (d.y == k)).sum())   # 584
print("MITM flows in other blocks:        ", ((d.m != k) & (d.y == k)).sum())   # 4
print("Total MITM flows:                  ", (d.y == k).sum())                  # 588
