"""Configuration of the benchmark: every hyper-parameter used in the paper and
the run-time state shared between modules.

All modules access these values as ``config.NAME`` (attribute lookup at call
time), so a value changed at run time (seed of the current run, output folder,
learning rates tried by the HPO protocol, command-line flags) is seen by every
module, exactly as with the module-level globals of the original single script.
Run_Config.json stores the upper-case values of this module for every run.
"""
from typing import List

import torch

# =========================================================
#  CONFIG
# =========================================================
META_ONLY = False
EXPLAINABILITY = True

# -------- ML/DL-learning hyper-parameters --------
SEED                  = 42            # overwritten per run by --seeds
NB_EPOCHES            = 50
SELECT_K_BEST         = 30
MIN_ROWS_PER_CLASS    = 5000
MAX_ROWS_PER_CLASS    = 500000
MIN_SAMPLES_PER_CLASS = 10
N_TOP_FEATURES_SHOW   = 15
SHAP_SAMPLE_SIZE      = 50            # background size for plots
LIME_SAMPLE_SIZE      = 20            # (kept for the plotting helpers)

# -------- XAI evaluation (revised protocol) --------
XAI_N_INSTANCES       = 100           # SAME test instances for SHAP and LIME
XAI_BACKGROUND        = 100           # background / masker size for SHAP
XAI_LIME_SAMPLES      = 1000          # LIME neighbourhood size (num_samples)
XAI_NOISE             = 0.01          # sigma for stability / infidelity
XAI_N_PERTURB         = 10            # perturbations per instance (infidelity)
XAI_TOP_K             = 5             # top-k for comprehensiveness / sufficiency
XAI_AGREE_K           = 10            # top-k for feature agreement
XAI_SPARSITY_EPS      = 0.01          # threshold after max-abs normalisation
WATERFALL_INSTANCE_IDX= 0
SPLIT_COEF            = [0.7, 0.10, 0.20] # train, validation, test
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------- Meta-learning hyper-parameters --------
META_EPISODES   = 1000          # number of meta-training episodes (outer iterations)
META_BATCH_TASKS= 4             # tasks per meta-update (MAML family)
N_WAY           = 5             # classes per episode (capped by num_classes)
K_SHOTS         = [5, 10, 20]   # support samples per class
Q_QUERY         = 15            # query samples per class
INNER_STEPS     = 5             # inner-loop gradient steps
INNER_LR        = 0.01          # inner-loop learning rate (initial value for Meta-SGD)
META_LR         = 0.001         # outer-loop (meta) learning rate
REPTILE_EPS     = 0.1           # Reptile interpolation coefficient
ADAPT_STEPS     = 30            # final adaptation steps on the full label space
ADAPT_SHOTS     = 50            # support samples per class for final adaptation
META_HIDDEN     = 64            # hidden width of the meta backbone
META_USE_REAL   = True          # [META] episodes/support from pre-SMOTE flows
PROTO_FULL_PROTOTYPES = False   # [META] False: prototypes from the 50-shot support

# -------- Optional protocols --------
LOAFO_SHOTS     = [5, 10, 20, 50]   # labelled flows of the held-out family
LOAFO_N_FAMILIES= 5                 # largest attack families held out in turn
LOAFO_MODELS    = ["XGBoost", "CatBoost", "DenseNet", "ResNet", "ProtoNet", "Meta-SGD"]
HPO_TRIALS      = 50
HPO_TIMEOUT_SEC = 3600              # identical wall-clock cap per model
HPO_MODELS      = ["XGBoost", "CatBoost", "DenseNet", "ResNet", "ProtoNet", "Meta-SGD"]

# -------- Plotting parameters --------
MINSIZE         = (6, 4)
FIGSIZE         = (7, 5)
TALSIZE         = (8, 5)
MAXSIZE         = (7, 6)
OUTPUT_PATH     = "results_R1"
OUT_DIR         = OUTPUT_PATH  # Current output directory: results/dataset_name

# -------- Run-time state (set while running; do not edit) --------
# Filled in run_dataset(); used by get_predict_fn() and the XAI metric functions
TREES_MODELS: List[str] = []
DL_MODELS: List[str] = []
META_MODELS: List[str] = []

LEAK_KEYWORDS = ("attack", "label")  # [LEAK] guard (e.g. attack_cat, Attack_label)

SAVE_PLOTS = True   # switched off inside LOAFO / HPO loops

# Command-line flags (set by ids_xai.cli.main)
RUN_LOAFO = False
RUN_HPO = False
