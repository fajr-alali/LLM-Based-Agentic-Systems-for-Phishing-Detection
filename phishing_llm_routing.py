"""LLM phishing detection and uncertainty-band routing on a common Nazario-Enron setup.

Pipeline
  1. Build the dataset: 1,000 phishing (Nazario) + 1,000 legitimate (Enron) emails.
  2. Stratified 80/20 split (1,600 train / 400 test); 200 validation emails drawn from the training set.
  3. Baseline: TF-IDF (10k) + Truncated SVD (300) + logistic regression, trained on the 1,600 training emails.
  4. Zero-shot LLM score: difference between the next-token logits of the first tokens of
     "phishing" and "legitimate" (Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct).
  5. Calibration: Platt scaling of each LLM score, fitted on the validation emails only.
  6. Routing: the baseline decides every email; emails with baseline probability inside a band
     are passed to the calibrated LLM, whose label replaces the baseline label.
  7. Statistics: bootstrap F1 intervals (2,000 resamples), exact McNemar tests with Holm correction.

Usage
  Full run (needs the two CSV files and about 1 h on a CPU):
      python phishing_llm_routing.py run --phish Nazario.csv --ham Enron.csv --out results
  Re-compute every table from the saved scores in results/ (seconds):
      python phishing_llm_routing.py evaluate --out results
"""
import argparse
import os
import re
import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from statsmodels.stats.multitest import multipletests

SEED = 42
N_BOOT = 2000
BANDS = [(0.1, 0.9), (0.2, 0.8)]
MODELS = {"0.5B": "Qwen/Qwen2.5-0.5B-Instruct", "1.5B": "Qwen/Qwen2.5-1.5B-Instruct"}
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"'\)\]]+", re.I)


# ----------------------------------------------------------------------------- data
def _read(path, keep_label=None):
    try:
        d = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
    except UnicodeDecodeError:
        d = pd.read_csv(path, encoding="ISO-8859-1", on_bad_lines="skip")
    d.columns = [c.strip().lower() for c in d.columns]
    if keep_label is not None and "label" in d.columns:
        d = d[pd.to_numeric(d["label"], errors="coerce") == keep_label]
    for c in ("sender", "subject", "body"):
        if c not in d.columns:
            d[c] = ""
    return d[["sender", "subject", "body"]].fillna("").astype(str)


def html_to_text(s):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(s, "html.parser")
    hrefs = [a.get("href", "") for a in soup.find_all("a")]
    return soup.get_text(" ") + " " + " ".join(h for h in hrefs if h)


def build_dataset(phish_path, ham_path, n_per_class=1000):
    parts = []
    for path, lab in ((phish_path, 1), (ham_path, 0)):
        d = _read(path, keep_label=lab)
        d["body"] = d["body"].map(html_to_text)
        d = d[d.body.str.strip().str.len() > 0].drop_duplicates(subset=["body"])
        d["label"] = lab
        parts.append(d)
    both = pd.concat(parts, ignore_index=True)
    both = both[~both.body.duplicated(keep=False)]  # drop bodies that occur in both classes
    df = pd.concat([both[both.label == lab].sample(n=n_per_class, random_state=SEED) for lab in (1, 0)],
                   ignore_index=True)
    df["urls"] = df.body.map(lambda b: URL_RE.findall(b))
    return df


def make_splits(labels):
    idx = np.arange(len(labels))
    tr, te = train_test_split(idx, test_size=0.2, stratify=labels, random_state=SEED)
    tr, te = np.sort(tr), np.sort(te)
    _, va = train_test_split(tr, test_size=200, stratify=labels[tr], random_state=SEED)
    return tr, np.sort(va), te


# ----------------------------------------------------------------------------- baseline
def _clean(t):
    t = re.sub(r"http\S+|www\S+|https\S+", "", t if isinstance(t, str) else "")
    return re.sub(r"\s+", " ", t.lower()).strip()


def run_baseline(df, tr, te):
    text = ("Sender: " + df.sender.map(_clean) + " Subject: " + df.subject.map(_clean) + " " + df.body.map(_clean)).values
    model = Pipeline([("tfidf", TfidfVectorizer(max_features=10000)),
                      ("lsa", TruncatedSVD(n_components=300, random_state=SEED)),
                      ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
    t0 = time.time()
    model.fit(text[tr], df.label.values[tr])
    t_train = time.time() - t0
    t0 = time.time()
    prob = model.predict_proba(text[te])[:, 1]
    t_pred = (time.time() - t0) / len(te)
    return prob, t_train, t_pred


# ----------------------------------------------------------------------------- LLM score
def llm_scores(df, rows, model_id, batch=4):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(os.cpu_count() or 2)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, low_cpu_mem_usage=True).eval()
    id_ph = tok("phishing", add_special_tokens=False).input_ids[0]
    id_leg = tok("legitimate", add_special_tokens=False).input_ids[0]
    subject = df.subject.fillna("").astype(str).values
    body = df.body.fillna("").astype(str).values

    def prompt(i):
        b = tok.decode(tok(body[i], add_special_tokens=False).input_ids[:300])
        msgs = [{"role": "system", "content": "You are an email security analyst."},
                {"role": "user", "content": "Is the following email a phishing email or a legitimate email? "
                 "Answer with one word: phishing or legitimate.\n\nSubject: " + subject[i] + "\n\n" + b}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    prompts = [prompt(i) for i in rows]
    scores, ntok = [], []
    t0 = time.time()
    with torch.inference_mode():
        for k in range(0, len(prompts), batch):
            enc = tok(prompts[k:k + batch], return_tensors="pt", padding=True)
            ntok += enc.attention_mask.sum(1).tolist()
            hidden = model.model(**enc).last_hidden_state[:, -1, :]  # last position only
            logits = model.lm_head(hidden).float()
            scores += (logits[:, id_ph] - logits[:, id_leg]).tolist()
    sec = (time.time() - t0) / len(prompts)
    return pd.DataFrame({"idx": rows, "y": df.label.values[rows], "llm_score": scores, "llm_tokens": ntok}), sec


# ----------------------------------------------------------------------------- calibration
def platt(score_val, y_val):
    """Platt scaling: logistic regression of the label on the raw LLM score (validation data only)."""
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(np.asarray(score_val).reshape(-1, 1), y_val)
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    return a, b


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    k = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(p[k == b].mean() - y[k == b].mean()) * (k == b).mean() for b in range(bins) if (k == b).any()))


def brier(y, p):
    return float(np.mean((p - y) ** 2))


# ----------------------------------------------------------------------------- evaluation
def evaluate(out):
    base = pd.read_csv(os.path.join(out, "baseline_test.csv"))
    timing = pd.read_csv(os.path.join(out, "timing.csv")).set_index("item")["seconds_per_email"]
    y, pb = base.y.values, base.p_baseline.values
    yb = (pb >= 0.5).astype(int)
    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, len(y), (N_BOOT, len(y)))

    def ci(pred):
        return np.percentile([f1_score(y[i], pred[i]) for i in boot], [2.5, 97.5])

    def fpr(pred):
        return ((pred == 1) & (y == 0)).sum() / (y == 0).sum()

    def row(name, pred, share=0.0, sec=np.nan, auc=np.nan, extra=None):
        lo, hi = ci(pred)
        r = dict(configuration=name, accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                 recall=recall_score(y, pred), f1=f1_score(y, pred), f1_lo=lo, f1_hi=hi, fpr=fpr(pred), auc=auc,
                 share_to_llm=share, seconds_per_email=sec)
        r.update(extra or {})
        return r

    rows = [row("Baseline", yb, sec=timing["baseline"], auc=roc_auc_score(y, pb))]
    calib, tests, bands = [], [], []
    for tag in MODELS:
        val = pd.read_csv(os.path.join(out, f"llm_{tag}_val.csv"))
        test = pd.read_csv(os.path.join(out, f"llm_{tag}_test.csv"))
        assert (test.idx.values == base.idx.values).all()
        a, b = platt(val.llm_score.values, val.y.values)
        s_val, s_test, y_val = val.llm_score.values, test.llm_score.values, val.y.values
        p_val_cal, p_test_cal = sigmoid(a * s_val + b), sigmoid(a * s_test + b)
        p_val_raw, p_test_raw = sigmoid(s_val), sigmoid(s_test)
        threshold = -b / a
        calib.append(dict(model=tag, a=a, b=b, score_threshold=threshold,
                          val_brier_raw=brier(y_val, p_val_raw), val_brier_cal=brier(y_val, p_val_cal),
                          val_ece_raw=ece(y_val, p_val_raw), val_ece_cal=ece(y_val, p_val_cal),
                          test_brier_raw=brier(y, p_test_raw), test_brier_cal=brier(y, p_test_cal),
                          test_ece_raw=ece(y, p_test_raw), test_ece_cal=ece(y, p_test_cal),
                          val_auc=roc_auc_score(y_val, s_val)))
        sec = timing[f"llm_{tag}"]
        y_raw = (s_test > 0).astype(int)
        y_cal = (p_test_cal >= 0.5).astype(int)
        rows.append(row(f"Qwen2.5-{tag}, zero-shot, uncalibrated", y_raw, 1.0, sec, roc_auc_score(y, s_test)))
        rows.append(row(f"Qwen2.5-{tag}, calibrated", y_cal, 1.0, sec, roc_auc_score(y, p_test_cal)))
        for lo, hi in BANDS:
            m = (pb > lo) & (pb < hi)
            for kind, yl in (("calibrated", y_cal), ("uncalibrated", y_raw)):
                yr = yb.copy()
                yr[m] = yl[m]
                rows.append(row(f"Routing to {tag} ({kind}), band {lo}-{hi}", yr, m.mean(), m.mean() * sec + timing["baseline"]))
                if kind == "calibrated" and lo == 0.1:
                    y_route = yr
            bands.append(dict(model=tag, band=f"{lo}-{hi}", n=int(m.sum()), baseline_correct=int((yb[m] == y[m]).sum()),
                              llm_uncalibrated_correct=int((y_raw[m] == y[m]).sum()), llm_calibrated_correct=int((y_cal[m] == y[m]).sum())))
        fam = []
        for name, pa, pq in (("LLM calibrated vs baseline", y_cal, yb), ("Routing 0.1-0.9 vs baseline", y_route, yb),
                             ("Routing 0.1-0.9 vs LLM calibrated", y_route, y_cal)):
            n01 = int(((pa == y) & (pq != y)).sum())
            n10 = int(((pa != y) & (pq == y)).sum())
            d = [f1_score(y[i], pa[i]) - f1_score(y[i], pq[i]) for i in boot]
            fam.append(dict(model=tag, comparison=name, a_right_b_wrong=n01, b_right_a_wrong=n10,
                            delta_f1=f1_score(y, pa) - f1_score(y, pq), delta_lo=np.percentile(d, 2.5), delta_hi=np.percentile(d, 97.5),
                            p=binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0))
        fam = pd.DataFrame(fam)
        fam["p_holm"] = multipletests(fam.p, method="holm")[1]  # Holm within each model's family of three tests
        tests.append(fam)
    metrics, mcnemar = pd.DataFrame(rows), pd.concat(tests, ignore_index=True)
    calibration, band_table = pd.DataFrame(calib), pd.DataFrame(bands)
    metrics.to_csv(os.path.join(out, "metrics.csv"), index=False)
    mcnemar.to_csv(os.path.join(out, "mcnemar_holm.csv"), index=False)
    calibration.to_csv(os.path.join(out, "calibration.csv"), index=False)
    band_table.to_csv(os.path.join(out, "band_decisions.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(metrics.round(4).to_string(index=False))
        print(mcnemar.to_string(index=False))
        print(calibration.round(4).to_string(index=False))
        print(band_table.to_string(index=False))
    return metrics, mcnemar, calibration, band_table


def run(args):
    os.makedirs(args.out, exist_ok=True)
    df = build_dataset(args.phish, args.ham)
    tr, va, te = make_splits(df.label.values)
    prob, t_train, t_pred = run_baseline(df, tr, te)
    pd.DataFrame({"idx": te, "y": df.label.values[te], "p_baseline": prob}).to_csv(os.path.join(args.out, "baseline_test.csv"), index=False)
    timing = [("baseline", t_pred)]
    for tag, mid in MODELS.items():
        s_val, _ = llm_scores(df, va, mid)
        s_test, sec = llm_scores(df, te, mid)
        s_val.to_csv(os.path.join(args.out, f"llm_{tag}_val.csv"), index=False)
        s_test.to_csv(os.path.join(args.out, f"llm_{tag}_test.csv"), index=False)
        timing.append((f"llm_{tag}", sec))
    pd.DataFrame(timing, columns=["item", "seconds_per_email"]).to_csv(os.path.join(args.out, "timing.csv"), index=False)
    print(f"baseline training {t_train:.1f} s")
    evaluate(args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--phish", required=True)
    r.add_argument("--ham", required=True)
    r.add_argument("--out", default="results")
    e = sub.add_parser("evaluate")
    e.add_argument("--out", default="results")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else evaluate(a.out)
