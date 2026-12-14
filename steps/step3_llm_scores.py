"""Step 3. Score the validation and test emails with the zero-shot LLMs.

    python steps/step3_llm_scores.py              # both models
    python steps/step3_llm_scores.py --model 0.5B

Score = next-token logit of the first token of "phishing" minus that of "legitimate".
Writes results/llm_<model>_val.csv, results/llm_<model>_test.csv and the LLM rows of results/timing.csv.
On a two-core CPU: about 2 s (0.5B) and 5 s (1.5B) per email.
"""
import argparse
import os

import pandas as pd

from _common import DATA, RESULTS
from phishing_llm_routing import MODELS, llm_scores, make_splits

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=list(MODELS), nargs="*", default=list(MODELS))
a = ap.parse_args()

df = pd.read_pickle(os.path.join(DATA, "dataset.pkl"))
tr, va, te = make_splits(df.label.values)
path = os.path.join(RESULTS, "timing.csv")
for tag in a.model:
    s_val, _ = llm_scores(df, va, MODELS[tag])
    s_val.to_csv(os.path.join(RESULTS, f"llm_{tag}_val.csv"), index=False)
    s_test, sec = llm_scores(df, te, MODELS[tag])
    s_test.to_csv(os.path.join(RESULTS, f"llm_{tag}_test.csv"), index=False)
    timing = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["item", "seconds_per_email"])
    timing = pd.concat([timing[timing.item != f"llm_{tag}"], pd.DataFrame([{"item": f"llm_{tag}", "seconds_per_email": sec}])])
    timing.to_csv(path, index=False)
    print(f"{tag}: {sec:.2f} s per test email")
