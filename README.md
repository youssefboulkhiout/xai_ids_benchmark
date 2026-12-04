# Leakage-free IoT Intrusion Detection Benchmark with XAI Evaluation

Code accompanying the manuscript **JISAS-D-26-07854 (revision R1)**:

> *<Paper title>* — <Authors>. Submitted to <Journal>, Elsevier, 2026.

The repository benchmarks classical machine-learning (ML), deep-learning (DL) and
meta-learning models for intrusion detection on five public IoT/network datasets,
and evaluates SHAP and LIME explanations with eight explanation-quality metrics.
All numbers, tables and figures in the revised manuscript can be regenerated with
the three commands in [Reproducing the results](#reproducing-the-results).

## Repository structure

```
xai-ids-benchmark/
├── xai_ids_benchmark.py        # entry point: full benchmark
├── revision_statistics.py      # entry point: statistical tests + CD diagram
├── parse_log.py                # entry point: run log -> CSV table
├── ids_xai/                    # implementation (Python package)
│   ├── config.py               # ALL hyper-parameters + shared run-time state
│   ├── runtime.py              # seeding, output folders, logging
│   ├── data.py                 # dataset specs, loading + leakage guard, feature selection, SMOTE
│   ├── models.py               # DL architectures (CNN, LSTM, Transformer, ResNet, DenseNet)
│   ├── meta.py                 # meta-learners, episodic sampling, meta-training/adaptation
│   ├── training.py             # torch training loop, model factories
│   ├── inference.py            # prediction wrappers, performance metrics
│   ├── xai.py                  # revised SHAP/LIME explanation-quality protocol (R1)
│   ├── xai_legacy.py           # first-version XAI metrics (not used; traceability only)
│   ├── plotting.py             # all figures
│   ├── pipeline.py             # per-model and per-dataset runs
│   ├── protocols.py            # LOAFO and HPO protocols
│   ├── cli.py                  # command-line interface
│   └── analysis/
│       ├── revision_stats.py   # Friedman/Nemenyi, CD diagram, family and XAI tests
│       └── log_parser.py       # run-log parser
├── datasets/README.md          # download links and expected file names
├── requirements.txt / pyproject.toml
├── CITATION.cff
└── LICENSE
```

The modular package is a re-organisation of the single script used for the paper
(`xai_ids_2_revised_after_hpo.py`, `revision_statistics_R1.py`, `parselog_R1.py`).
Every function and class is unchanged and every parameter keeps its value. Values that
change during a run (seed, output folder, learning rates tried by HPO, command-line
flags) live in `ids_xai/config.py` and are read by all modules at call time.

## Installation

```bash
git clone https://github.com/<user>/<repo>.git
cd <repo>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # or: pip install -e ".[hpo]"
```

A CUDA GPU is used automatically if available (PyTorch); the code also runs on CPU.

## Data

The datasets are public but not redistributed here. Download them and place one
CSV per dataset in `datasets/` with the names given in [`datasets/README.md`](datasets/README.md):

```
datasets/
├── RT-IoT2022.csv
├── CIC-IDS2017.csv
├── UNSW-NB15.csv
├── NSL-KDD.csv
└── ML-EdgeIIoT.csv
```

## Reproducing the results

Run all commands from the repository root.

**1. Main benchmark** (5 seeds × 5 datasets, all models, SHAP/LIME metrics):

```bash
python xai_ids_benchmark.py                 # seeds 0 1 2 3 42, all datasets
```

Optional protocols reported in the revision:

```bash
python xai_ids_benchmark.py --loafo         # leave-one-attack-family-out (class-disjoint)
python xai_ids_benchmark.py --hpo           # budget-matched Optuna tuning (50 trials / 1 h per model)
```

Other options: `--seeds 42`, `--datasets UNSW-NB15 NSL-KDD`, `--no-xai` (skip SHAP/LIME, fast run),
`--meta-only`. Dataset keys: `RT-IoT2022`, `CIC-IDS2017`, `UNSW-NB15`, `NSL-KDD`, `EdgeIIoT`.
`python -m ids_xai ...` (or `ids-xai ...` after `pip install -e .`) is equivalent.

**2. Statistical analysis and CD diagram:**

```bash
python revision_statistics.py results_R1/ALL_Results_seeds.csv
```

Results are averaged over seeds before the dataset-level tests. The script prints all
test statistics and writes `CD_Diagram_MacroF1.pdf` to the current directory.

**3. (Optional) Table from a run log:**

```bash
python parse_log.py results_R1/run_log_YYYYMMDD_HHMMSS.txt     # -> log_results.csv
```

## Outputs

```
results_R1/
├── run_log_<timestamp>.txt          # full console log incl. library versions
├── ALL_Results_seeds.csv            # one row per dataset × model × seed
├── ALL_Results_mean_sd.csv          # mean, SD and count over seeds
└── seed_<s>/<dataset>/
    ├── <dataset>_Results.csv        # performance + XAI metrics per model
    ├── <dataset>_<model>_XAI_instances.csv   # per-instance SHAP/LIME metrics
    ├── <dataset>_LOAFO.csv / <dataset>_HPO.csv   # when --loafo / --hpo
    ├── Class_Mapping.csv, Selected_Features.csv, Run_Config.json
    └── *.jpg                        # confusion matrices, ROC, SHAP/LIME plots, loss curves
```

## Main settings (as used in the paper)

All values are defined in [`ids_xai/config.py`](ids_xai/config.py).

| Setting | Value |
|---|---|
| Split (train / val / test) | 70 / 10 / 20 %, stratified |
| Feature selection | SelectKBest (ANOVA F), k = 30, fitted on the training split |
| Class balancing | SMOTE on the training split only, minority classes raised to 5,000 |
| Min. / max. records per class | 10 / 500,000 |
| DL training | Adam, lr = 0.001, 50 epochs, early stopping (patience 7), batch 256 |
| Meta-learning | 1,000 episodes, 5-way, K ∈ {5, 10, 20}, 15 queries, 5 inner steps, inner lr 0.01, meta lr 0.001, final adaptation 50 shots / 30 steps |
| XAI evaluation | 100 test instances, 100 SHAP background samples, 1,000 LIME samples, σ = 0.01, top-k = 5, agreement k = 10 |
| Seeds | 0, 1, 2, 3, 42 |

## Reproducibility notes

- All random number generators (Python, NumPy, PyTorch, CUDA, DataLoader) are seeded, and
  `Run_Config.json` stores the full configuration of every run.
- On GPU, a few PyTorch kernels are not bit-wise deterministic, so DL and meta-learning scores
  may differ from the paper in the last decimals; the conclusions are unaffected.
- The library versions used are printed at the top of each run log (`Versions: ...`).
- A full run with XAI on all datasets and seeds is long (many hours); `--no-xai` and
  `--seeds 42` give a quick check.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## License

Released under the MIT License (see `LICENSE`). The datasets remain under the licences of
their original providers.
