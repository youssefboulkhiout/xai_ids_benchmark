"""Reproducibility and logging helpers: seeding, output folders, console tee."""

import os
import sys
import datetime
import random

import numpy as np
import torch

from . import config


def set_all_seeds(seed: int) -> None:
    """[SEED] Seed every RNG used by the pipeline."""
    config.SEED = int(seed)
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def set_output_dir(dataset_name: str) -> str:
    """Point all figure/CSV saving to results/seed_<s>/<dataset_name>/ and create it."""
    config.OUT_DIR = os.path.join(config.OUTPUT_PATH, f"seed_{config.SEED}", dataset_name)
    os.makedirs(config.OUT_DIR, exist_ok=True)
    return config.OUT_DIR


class Tee:
    def __init__(self, *files):
        self.files = files
    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()
    def flush(self):
        for f in self.files:
            f.flush()


def setup_logging() -> None:
    """Duplicate stdout to a timestamped log file in OUTPUT_PATH."""
    os.makedirs(config.OUTPUT_PATH, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file_name = os.path.join(config.OUTPUT_PATH, f"run_log_{timestamp}.txt")
    log_file = open(output_file_name, "w", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_file)
    print(f"Logging to: {output_file_name}")
