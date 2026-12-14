"""Step 1. Build the common dataset and the train / validation / test split.

    python steps/step1_build_dataset.py --phish Nazario.csv --ham Enron.csv

Writes data/dataset.pkl (email texts, not tracked by git) and splits/split_indices.csv.
"""
import argparse
import os

import pandas as pd

from _common import DATA, SPLITS
from phishing_llm_routing import build_dataset, make_splits

ap = argparse.ArgumentParser()
ap.add_argument("--phish", required=True, help="Kaggle Nazario phishing CSV")
ap.add_argument("--ham", required=True, help="Kaggle Enron CSV (label 0 rows are used)")
a = ap.parse_args()

df = build_dataset(a.phish, a.ham)
df.to_pickle(os.path.join(DATA, "dataset.pkl"))
tr, va, te = make_splits(df.label.values)
val = set(va)
rows = [(i, int(df.label.values[i]), "train", "validation" if i in val else "") for i in tr]
rows += [(i, int(df.label.values[i]), "test", "") for i in te]
split = pd.DataFrame(rows, columns=["idx", "label", "split", "subset"]).sort_values("idx")
split.to_csv(os.path.join(SPLITS, "split_indices.csv"), index=False)
print(f"{len(df)} emails ({int(df.label.sum())} phishing); train {len(tr)}, validation {len(va)}, test {len(te)}")
