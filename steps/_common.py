"""Shared paths for the step scripts."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "data")          # built dataset (not tracked by git)
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")
SPLITS = os.path.join(ROOT, "splits")
for d in (DATA, RESULTS, FIGURES, SPLITS):
    os.makedirs(d, exist_ok=True)
