"""Step 6 (optional check). Does the score miss answers that start with a capital letter?

The score compares only the lowercase first tokens ("ph", "leg"). This check scores 40 test emails
(20 per class) with Qwen2.5-0.5B and compares labels with and without the capitalised forms
("Ph", "Leg"). In our run the most likely first token was "leg" for 39 of 40 emails and adding the
capitalised forms changed 1 of 40 labels.

    python steps/step6_answer_case_check.py
"""
import collections
import os

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from _common import DATA, RESULTS
from phishing_llm_routing import make_splits

df = pd.read_pickle(os.path.join(DATA, "dataset.pkl"))
tr, va, te = make_splits(df.label.values)
lab = df.label.values
rng = np.random.default_rng(0)
pick = np.concatenate([rng.choice(te[lab[te] == 1], 20, replace=False), rng.choice(te[lab[te] == 0], 20, replace=False)])

mid = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(mid)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.float32).eval()
ids = {w: tok(w, add_special_tokens=False).input_ids[0] for w in ["phishing", "legitimate", "Phishing", "Legitimate"]}
subject, body = df.subject.astype(str).values, df.body.astype(str).values


def prompt(i):
    b = tok.decode(tok(body[i], add_special_tokens=False).input_ids[:300])
    msgs = [{"role": "system", "content": "You are an email security analyst."},
            {"role": "user", "content": "Is the following email a phishing email or a legitimate email? "
             "Answer with one word: phishing or legitimate.\n\nSubject: " + subject[i] + "\n\n" + b}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


rows, top = [], collections.Counter()
with torch.inference_mode():
    for k in range(0, len(pick), 8):
        sel = pick[k:k + 8]
        enc = tok([prompt(i) for i in sel], return_tensors="pt", padding=True)
        prob = torch.softmax(model(**enc).logits[:, -1, :].float(), -1)
        for j, i in enumerate(sel):
            top[tok.decode([int(prob[j].argmax())])] += 1
            rows.append(dict(y=int(lab[i]), **{w: float(prob[j, v]) for w, v in ids.items()}))
R = pd.DataFrame(rows)
lower = (R.phishing > R.legitimate).astype(int)
both = ((R.phishing + R.Phishing) > (R.legitimate + R.Legitimate)).astype(int)
print("most likely first token:", top.most_common(4))
print(f"labels changed by adding capitalised forms: {(lower != both).sum()} of {len(R)}")
R.to_csv(os.path.join(RESULTS, "answer_case_check.csv"), index=False)
