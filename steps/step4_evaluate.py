"""Step 4. Calibrate the LLM scores on the validation emails (Platt scaling), apply uncertainty-band
routing and compute all metrics and paired tests on the test emails.

    python steps/step4_evaluate.py

Reads the files of steps 2 and 3 and writes results/metrics.csv, mcnemar_holm.csv,
calibration.csv and band_decisions.csv. Runs in under a minute.
"""
from _common import RESULTS
from phishing_llm_routing import evaluate

evaluate(RESULTS)
