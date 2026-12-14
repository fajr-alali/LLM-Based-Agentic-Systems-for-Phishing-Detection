# LLM-Based Agentic Systems for Phishing Detection

Code and results for the supporting experiment of the systematic literature review
*LLM-Based Phishing Detection: A Systematic Literature Review of Agent Architectures, Tool Integration, and Adaptive Orchestration*.

The experiment tests two claims that come out of the review, on one common dataset and one protocol:

1. LLM detectors hold up against a strong non-LLM baseline.
2. Adaptive (uncertainty-band) routing reduces LLM cost without losing accuracy.

## Setup

| Component | Details |
| --- | --- |
| Data | 1,000 phishing emails (Nazario) and 1,000 legitimate emails (Enron), HTML converted to text, empty, duplicate and cross-class bodies removed, sampled with seed 42 |
| Split | Stratified 80/20: 1,600 training and 400 test emails (200 per class); 200 validation emails (100 per class) drawn from the training set |
| Baseline | TF-IDF (10,000 features) + Truncated SVD (300) + logistic regression, trained on the 1,600 training emails |
| LLMs | Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct, zero-shot, subject + first 300 body tokens; score = logit of the first token of "phishing" minus that of "legitimate" |
| Calibration | Platt scaling of each LLM score, fitted on the 200 validation emails only; phishing if the calibrated probability is at least 0.5 |
| Routing | The baseline decides every email; emails with baseline probability inside the band (0.1–0.9, and 0.2–0.8 as a check) go to the calibrated LLM |
| Statistics | F1 with 95% bootstrap intervals (2,000 resamples, seed 42); exact McNemar tests with Holm correction within each model's three comparisons |

## Main results (400 test emails)

| Configuration | F1 (95% CI) | FPR | Sent to LLM | Time per email |
| --- | --- | --- | --- | --- |
| TF-IDF + Truncated SVD + LR baseline | 0.987 (0.975–0.997) | 0.005 | 0% | 0.3 ms |
| Qwen2.5-0.5B, calibrated | 0.571 (0.511–0.627) | 0.375 | 100% | 2.2 s |
| Qwen2.5-1.5B, calibrated | 0.751 (0.705–0.798) | 0.305 | 100% | 4.9 s |
| Routing to 0.5B, band 0.1–0.9 | 0.788 (0.741–0.830) | 0.200 | 44% | 1.0 s |
| Routing to 1.5B, band 0.1–0.9 | 0.859 (0.822–0.896) | 0.155 | 44% | 2.2 s |
| Routing to 1.5B, band 0.2–0.8 | 0.929 (0.900–0.956) | 0.055 | 19% | 0.9 s |

Without calibration the two LLMs reach F1 0.020 and 0.668; calibration lowers the test expected calibration error
from 0.46 to 0.04 (0.5B) and from 0.48 to 0.07 (1.5B). Times are CPU times on a shared two-core machine.
Full tables: `results/metrics.csv`, `results/mcnemar_holm.csv`, `results/calibration.csv`, `results/band_decisions.csv`.

## Reproducing

```bash
pip install -r requirements.txt

# Re-compute all tables from the saved per-email scores (a few seconds)
python phishing_llm_routing.py evaluate --out results

# Full run from the raw corpora (about 1 hour on a CPU)
python phishing_llm_routing.py run --phish Nazario.csv --ham Enron.csv --out results_rerun
```

`Nazario.csv` and `Enron.csv` are the Kaggle releases of the Nazario phishing corpus and the Enron email corpus
(columns `sender`, `subject`, `body`; in `Enron.csv` only rows with `label` 0 are used). The email texts are not
included in this repository.

## Files

| Path | Content |
| --- | --- |
| `phishing_llm_routing.py` | Data preparation, split, baseline, LLM scoring, calibration, routing and statistics |
| `results/baseline_test.csv` | Baseline phishing probability for each test email (row index and label only, no text) |
| `results/llm_*_test.csv`, `results/llm_*_val.csv` | Raw LLM score and prompt length for each test and validation email |
| `results/timing.csv` | Seconds per email for the baseline and each LLM |
| `results/*.csv` (others) | Metrics, paired tests, calibration and in-band decisions |
