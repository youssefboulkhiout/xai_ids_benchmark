"""Command-line entry point.

    python xai_ids_benchmark.py [--seeds 0 1 2 3 42] [--datasets ...]
                                [--loafo] [--hpo] [--no-xai] [--meta-only]
or equivalently ``python -m ids_xai ...``.
"""

import os
import sys
import argparse
import warnings

import numpy as np
import pandas as pd
import torch
import shap

from . import config
from .data import DATASETS
from .pipeline import run_dataset
from .runtime import setup_logging

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser(description="Leakage-free IoT IDS benchmark (R1)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 42])
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS.keys()))
    ap.add_argument("--loafo", action="store_true", help="run the class-disjoint protocol")
    ap.add_argument("--hpo", action="store_true", help="run budget-matched tuning")
    ap.add_argument("--no-xai", action="store_true", help="skip SHAP/LIME (fast runs)")
    ap.add_argument("--meta-only", action="store_true")
    args = ap.parse_args()
    config.RUN_LOAFO, config.RUN_HPO = args.loafo, args.hpo
    config.EXPLAINABILITY = not args.no_xai
    config.META_ONLY = args.meta_only

    setup_logging()
    print(f"Versions: python {sys.version.split()[0]}, numpy {np.__version__}, "
          f"pandas {pd.__version__}, torch {torch.__version__}, shap {shap.__version__}, "
          f"xgboost {__import__('xgboost').__version__}, lightgbm {__import__('lightgbm').__version__}, "
          f"catboost {__import__('catboost').__version__}")
    print(f"Seeds: {args.seeds} | datasets: {args.datasets}\n")
    all_res = []
    for seed in args.seeds:
        for dataset_name in args.datasets:
            r = run_dataset(dataset_name, seed)
            if r is not None:
                all_res.append(r.reset_index().rename(columns={"index": "model"}))
                pd.concat(all_res).to_csv(os.path.join(config.OUTPUT_PATH, "ALL_Results_seeds.csv"),
                                          index=False)
    if all_res:
        df = pd.concat(all_res)
        cols = [c for c in df.columns if c not in ("dataset", "model")]
        df[cols] = df[cols].apply(pd.to_numeric, errors="coerce")
        num = [c for c in cols if c != "seed"]
        summ = df.groupby(["dataset", "model"])[list(num)].agg(["mean", "std", "count"])
        summ.to_csv(os.path.join(config.OUTPUT_PATH, "ALL_Results_mean_sd.csv"))
        print("Saved ALL_Results_seeds.csv and ALL_Results_mean_sd.csv")
    print("All datasets processed.")
