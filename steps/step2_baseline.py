"""Step 2. Train the TF-IDF + Truncated SVD + logistic regression baseline and score the test emails.

    python steps/step2_baseline.py

Writes results/baseline_test.csv and the baseline row of results/timing.csv.
"""
import os

import pandas as pd

from _common import DATA, RESULTS
from phishing_llm_routing import make_splits, run_baseline

df = pd.read_pickle(os.path.join(DATA, "dataset.pkl"))
tr, va, te = make_splits(df.label.values)
prob, t_train, t_pred = run_baseline(df, tr, te)
pd.DataFrame({"idx": te, "y": df.label.values[te], "p_baseline": prob}).to_csv(os.path.join(RESULTS, "baseline_test.csv"), index=False)

path = os.path.join(RESULTS, "timing.csv")
timing = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["item", "seconds_per_email"])
timing = pd.concat([timing[timing.item != "baseline"], pd.DataFrame([{"item": "baseline", "seconds_per_email": t_pred}])])
timing.to_csv(path, index=False)
print(f"training {t_train:.1f} s, prediction {t_pred * 1000:.2f} ms per email")
