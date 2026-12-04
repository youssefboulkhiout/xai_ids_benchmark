"""
IoT Intrusion Detection benchmarking pipeline with XAI evaluation.

For each dataset: load/clean -> split -> scale -> train ML (trees), DL
(CNN/LSTM) and meta-learning models (Reptile, MAML, FOMAML, Meta-SGD, ANIL,
BOIL, ProtoNet) -> compute performance metrics -> compute SHAP and LIME
explanations -> evaluate explanation quality (fidelity, infidelity, sparsity,
stability, comprehensiveness, sufficiency, feature agreement, rank
correlation) -> save figures and a per-dataset results CSV to OUTPUT_PATH.

REVISION (JISAS-D-26-07854 R1) -- changes with respect to xai_ids_2.py
-----------------------------------------------------------------------
[LEAK]  Explicit label column per dataset; label-derived columns (attack_cat,
        Attack_label, Attack_Type, ...) and identifier columns (IPs, ports,
        timestamps) are dropped; a leakage guard aborts if a feature still
        determines the label (Section 3.1 of the paper).
[SEED]  All RNGs (python, numpy, torch, CUDA, DataLoader) are seeded; the whole
        pipeline can be repeated over several seeds (--seeds 0 1 2 3 42).
[META]  Episodes and the final 50-shot adaptation set are drawn from REAL
        (pre-SMOTE) training flows; ProtoNet deployment prototypes are computed
        from the same 50-shot support set (not from the full training set).
[XAI]   Explanation metrics re-implemented (function evaluate_explanations):
        same instances for SHAP and LIME; both explain the probability of the
        predicted class; LIME uses all features and continuous (non-discretised)
        inputs; sparsity = share of negligible attributions after max-abs
        normalisation (higher = sparser); comprehensiveness/sufficiency on the
        predicted-class probability; agreement computed per instance; SHAP for
        torch models (DL and meta) uses the same model-agnostic explainer.
[FAIL]  Any XAI failure is stored as NaN, never as 0.
[LOAFO] Optional leave-one-attack-family-out protocol (--loafo).
[HPO]   Optional budget-matched Optuna tuning (--hpo).

USAGE (run from the repository root; input CSVs are read from ./datasets/)
-----------------------------------------------------------------------
  python xai_ids_benchmark.py                          # 5 seeds x 5 datasets
  python xai_ids_benchmark.py --seeds 42 --datasets UNSW-NB15
  python xai_ids_benchmark.py --loafo                  # + leave-one-family-out
  python xai_ids_benchmark.py --hpo                    # + budget-matched HPO
  python xai_ids_benchmark.py --no-xai                 # skip SHAP/LIME
Outputs are written to ./results_R1/ (see README.md).
"""
import argparse
import random
import re

# =========================================================
# Imports
# =========================================================
# -------- Standard library --------
import os
import sys
import copy
import time
import datetime
import warnings
from dataclasses import dataclass, field
from typing import Tuple, Optional, List
# -------- Scientific stack --------
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from tqdm import tqdm
# -------- PyTorch --------
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
# -------- scikit-learn --------
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.metrics import (
    auc, accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, cohen_kappa_score, roc_curve,
    confusion_matrix, classification_report
)
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
# -------- Gradient boosting (optional model choices) --------
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
# -------- Explainability --------
import shap
from lime.lime_tabular import LimeTabularExplainer
# -------- Meta-learning engine  --------
from collections import OrderedDict
from imblearn.over_sampling import SMOTE, RandomOverSampler

warnings.filterwarnings("ignore")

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

def set_all_seeds(seed: int) -> None:
    """[SEED] Seed every RNG used by the pipeline."""
    global SEED
    SEED = int(seed)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def set_output_dir(dataset_name: str) -> str:
    """Point all figure/CSV saving to results/seed_<s>/<dataset_name>/ and create it."""
    global OUT_DIR
    OUT_DIR = os.path.join(OUTPUT_PATH, f"seed_{SEED}", dataset_name)
    os.makedirs(OUT_DIR, exist_ok=True)
    return OUT_DIR

# Filled in run_dataset(); used by get_predict_fn() and the XAI metric functions
TREES_MODELS: List[str] = []
DL_MODELS: List[str] = []
META_MODELS: List[str] = []


# =========================================================
# Tee class to print to screen and file
# =========================================================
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
    os.makedirs(OUTPUT_PATH, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file_name = os.path.join(OUTPUT_PATH, f"run_log_{timestamp}.txt")
    log_file = open(output_file_name, "w", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_file)
    print(f"Logging to: {output_file_name}")


# =========================================================
# DatasetSpec
# =========================================================
@dataclass
class DatasetSpec:
    name: str
    folder: str = "datasets"
    csv_file: str = field(init=False)
    min_rows_per_class: int = MIN_ROWS_PER_CLASS
    max_rows_per_class: int = MAX_ROWS_PER_CLASS
    min_samples_per_class: int = MIN_SAMPLES_PER_CLASS
    label_column: Optional[str] = None      # [LEAK] explicit target column
    drop_columns: tuple = ()                # identifiers (IPs, ports, time, ids)
    leak_columns: tuple = ()                # label-derived columns (never features)
    benign_aliases: tuple = ("benign", "normal", "normal.", "benigntraffic",
                             "0", "no", "background", "legitimate")
    label_candidates: tuple = ("Label", "label", "Attack_cat", "attack_cat",
                               "Attack", "attack", "class", "Class",
                               "category", "Category", "output", "type")
    def __post_init__(self): self.csv_file = f"{self.name}.csv"


def _norm(c: str) -> str:
    """Normalise a column name for matching ('Dst Port' == 'dst_port' == 'Dst.Port')."""
    return re.sub(r"[\s_\.\-/]", "", str(c).strip().lower())


# [LEAK] Identifier and label-derived columns are removed explicitly.
# In the run reported in the first version only "id" was dropped, so that
# attack_cat (UNSW-NB15), Attack_label (Edge-IIoTset), IPs and ports were used
# as features.

# [LEAK] the short spec below (only "id" dropped) was used in the first version:
# DATASETS = {name: DatasetSpec(name=..., drop_columns=("id",)) ...}
DATASETS = {
    "RT-IoT2022": DatasetSpec(name="RT-IoT2022", label_column="Attack_type",
        drop_columns=("id", "id.orig_p", "id.resp_p")),
    "CIC-IDS2017": DatasetSpec(name="CIC-IDS2017", label_column="Label",
        drop_columns=("id", "Flow ID", "Source IP", "Src IP", "Destination IP",
                      "Dst IP", "Timestamp", "Source Port", "Src Port",
                      "Destination Port", "Dst Port"),
        leak_columns=("Attack Type", "Attack_Type")),
    "UNSW-NB15": DatasetSpec(name="UNSW-NB15", label_column="Label",
        drop_columns=("id", "srcip", "sport", "dstip", "dsport", "Stime", "Ltime"),
        leak_columns=("attack_cat",)),
    "NSL-KDD": DatasetSpec(name="NSL-KDD", label_column="class",
        drop_columns=("id", "num_outbound_cmds", "difficulty", "difficulty_level")),
    "EdgeIIoT": DatasetSpec(name="ML-EdgeIIoT", label_column="Attack_type",
        drop_columns=("id", "frame.time", "ip.src_host", "ip.dst_host",
                      "arp.src.proto_ipv4", "arp.dst.proto_ipv4", "tcp.srcport",
                      "tcp.dstport", "udp.port", "udp.stream", "icmp.transmit_timestamp",
                      "http.file_data", "http.request.full_uri", "http.request.uri.query",
                      "tcp.options", "tcp.payload", "mqtt.msg"),
        leak_columns=("Attack_label",)),
}

LEAK_KEYWORDS = ("attack", "label")  # [LEAK] guard (e.g. attack_cat, Attack_label)


def _detect_label_column(df: pd.DataFrame, spec: DatasetSpec) :
    cols = {c.strip().lower(): c for c in df.columns}
    if spec.label_column and spec.label_column.strip().lower() in cols:
        return cols[spec.label_column.strip().lower()]
    if spec.label_column:
        print(f" [warn] label column '{spec.label_column}' not found; falling back to detection")
    for cand in spec.label_candidates:
        key = cand.strip().lower()
        if key in cols: return cols[key]
    # fallback: last object column with a small number of unique values
    for c in reversed(df.columns):
        if df[c].dtype == object and df[c].nunique(dropna=True) <= 60:
            return c
    return None


def leakage_guard(df: pd.DataFrame, y: pd.Series, spec: DatasetSpec) -> pd.DataFrame:
    """[LEAK] Drop declared identifier/label-derived columns, drop any remaining
    column whose name looks label-derived, and warn about features that
    determine the label almost perfectly."""
    drop_norm = {_norm(c) for c in spec.drop_columns + spec.leak_columns}
    to_drop = [c for c in df.columns if _norm(c) in drop_norm]
    suspicious = [c for c in df.columns if c not in to_drop
                  and any(k in _norm(c) for k in LEAK_KEYWORDS)]
    if to_drop: print(f" dropped identifier/label-derived columns: {to_drop}")
    if suspicious:
        print(f" [LEAK] dropped columns whose name looks label-derived: {suspicious}")
    df = df.drop(columns=to_drop + suspicious)
    # purity check: a feature with few distinct values that maps (almost)
    # one-to-one onto the label is reported for manual inspection
    yv = y.loc[df.index]
    for c in df.columns:
        nu = df[c].nunique(dropna=True)
        if 1 < nu <= 50:
            purity = (pd.crosstab(df[c], yv).max(axis=1).sum()) / len(yv)
            if purity >= 0.999 and yv.nunique() > 1:
                print(f" [LEAK-CHECK] feature '{c}' ({nu} values) determines the "
                      f"label for {100*purity:.2f}% of rows -- inspect it")
    return df


def load_dataset(spec: DatasetSpec, rng: np.random.Generator
                 ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray,
                                     LabelEncoder, List[str]]]:
    """Load, clean and encode a dataset. Returns (X, y, y_labels, le, feature_names)."""
    print(f"Loading dataset {spec.name}...")
    path = os.path.join(spec.folder, spec.csv_file)
    
    if not os.path.exists(path):
        print(f" [warn] File not found: {path}")
        return None

    df = pd.read_csv(path)
    if df is None or df.empty:
        print(f" [warn] Empty dataframe: {path}")
        return None

    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    df.columns = [str(c).strip() for c in df.columns]

    label_col = _detect_label_column(df, spec)
    if label_col is None:
        print(f" [warn] no label column detected in {os.path.basename(path)}; skipped")
        return None

    df = df.rename(columns={label_col: "__label__"})

    print(f" label column: {label_col}")
    if spec.name == "UNSW-NB15":
        df["__label__"] = df["__label__"].fillna("Normal")
        df["__label__"] = df["__label__"].replace({"": "Normal", " ": "Normal"})

    # ---- cleaning -----------------------------------------------------
    y_raw = df.pop("__label__").astype(str).str.strip().str.lower()
    y_raw = y_raw.replace({a: "benign" for a in spec.benign_aliases})
    if y_raw.nunique() == 2:  # binary: name the positive class "attack"
        y_raw = y_raw.where(y_raw == "benign", "attack")
    df = leakage_guard(df, y_raw, spec)

    df = df.drop(columns=[c for c in ("difficulty",) if c in df.columns], errors="ignore")

    # Handle object columns
    obj_cols = df.select_dtypes(include="object").columns
    for c in obj_cols:
        coerced = pd.to_numeric(df[c], errors="coerce")
        if coerced.notna().mean() > 0.95:
            df[c] = coerced
        elif df[c].nunique() <= 200:
            df[c] = df[c].astype("category").cat.codes.astype(np.float32)
        else:
            df = df.drop(columns=[c])

    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)

    mask = df.notna().all(axis=1)
    df, y_raw = df[mask], y_raw[mask]

    nunique = df.nunique()
    df = df.loc[:, nunique > 1]

    dup_mask = ~df.duplicated()
    df, y_raw = df[dup_mask], y_raw[dup_mask]

    # Class filtering & subsampling (label-only operations, before splitting).
    # NOTE: tau_min is applied to the class counts of the WHOLE cleaned dataset
    # (e.g. Heartbleed: 11 records kept -> 8 in the training split).
    counts = y_raw.value_counts()
    removed = counts[counts < spec.min_samples_per_class]
    if len(removed): print(f" classes removed (< {spec.min_samples_per_class} records): {dict(removed)}")
    keep_classes = counts[counts >= spec.min_samples_per_class].index
    sel = y_raw.isin(keep_classes)
    df, y_raw = df[sel], y_raw[sel]

    idx_keep = []
    for cls, grp in y_raw.groupby(y_raw):
        idx = grp.index.to_numpy()
        if len(idx) > spec.max_rows_per_class:
            idx = rng.choice(idx, spec.max_rows_per_class, replace=False)
        idx_keep.append(idx)

    idx_keep = np.concatenate(idx_keep)
    df = df.loc[idx_keep]
    y_raw = y_raw.loc[idx_keep]
    y_labels = y_raw.values

    le = LabelEncoder()
    y = le.fit_transform(y_labels)
    X = df.to_numpy(dtype=np.float32)

    classes = list(le.classes_)
    feature_names = list(df.columns)

    print(f" cleaned: X={X.shape}, {len(classes)} classes")
    print(f" features ({len(feature_names)}): {feature_names}")
    print(f" class counts: {dict(pd.Series(y_labels).value_counts())}")
    """
    # SAVE TO ONE CSV FILE 
    output_dir = "processed_datasets"
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"{spec.name}_processed.csv")
    final_df = pd.DataFrame(X, columns=feature_names)
    final_df['__label__'] = y
    final_df['label_name'] = y_labels  
    final_df.to_csv(output_file, index=False)
    print(f"   → Saved to single file: {output_file}")
    print(f"      Shape: {final_df.shape}")
    """
    return X, y, y_labels, le, feature_names


# =========================================================
# FEATURE SELECTION
# =========================================================
def select_features(dataset_name, X_tr, X_va, X_te, y_tr, X_full, 
                    feature_names, k=SELECT_K_BEST, score_func=f_classif):    
    n_features = X_tr.shape[1]
    if k is None or k >= n_features:
        print(f"Feature selection skipped (k={k}, features={n_features})")
        return X_tr, X_va, X_te, X_full, feature_names, None

    selector = SelectKBest(score_func=score_func, k=k)
    X_tr_new = selector.fit_transform(X_tr, y_tr)
    X_va_new = selector.transform(X_va)
    X_te_new = selector.transform(X_te)
    X_full_new = selector.transform(X_full)
    mask = selector.get_support()
    selected = [f for f, keep in zip(feature_names, mask) if keep]
    scores = selector.scores_[mask]

    print(f"SelectKBest ({score_func.__name__}): {n_features} -> {len(selected)} features")
    ranking = sorted(zip(selected, scores), key=lambda t: -t[1])
    for fname, score in ranking: print(f"\t {fname:35}: {score:.2f}")
    # Save the ranking for reporting (results/<dataset>/Selected_Features.csv)
    pd.DataFrame(ranking, columns=["feature", f"{score_func.__name__}_score"]) \
        .to_csv(os.path.join(OUT_DIR, "Selected_Features.csv"), index=False)
        
    plot_feature_scores(dataset_name, selected, scores, score_func.__name__)
    return X_tr_new, X_va_new, X_te_new, X_full_new, selected, selector


def plot_feature_scores(dataset_name, selected, scores,
                        score_func_name="f_classif", top_k=None):    
    print("plot_feature_scores()...") 
    if top_k is None: top_k = len(selected)
    top_kk = min(top_k, N_TOP_FEATURES_SHOW)
    # Sort by score descending
    ranking = sorted(zip(selected, scores), key=lambda t: t[1], reverse=True)
    ranking = (ranking[:top_kk])[::-1]   
    features, score_vals = zip(*ranking)
    score_vals = np.array(score_vals)    
    # === Log10 Normalization 
    plot_scores = np.log(score_vals + 1e-10)    
    # Color mapping on the (log) scores
    norm = plt.Normalize(plot_scores.min(), plot_scores.max())
    colors = plt.cm.winter_r(norm(plot_scores))    
    # Plot
    plt.figure(figsize=(MINSIZE[0], 1+top_kk*.25))         
    plt.barh(range(len(plot_scores)), plot_scores, 
             color=colors, edgecolor="black", alpha=0.9)    
    plt.yticks(range(len(plot_scores)), features)
    plt.grid(axis="x", linestyle="--", alpha=0.3)
    plt.title(f"Feature Scores ({dataset_name})")
    plt.xlabel(f"Log({score_func_name} Score)")
    plt.ylabel("Feature")
    plt.tight_layout()    
    # Save
    path_out = os.path.join(OUT_DIR, f"{dataset_name}_Feature_Log(Score).jpg")
    plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
    plt.show() 
    plt.close()
    

# =========================================================
# CLASS BALANCING (SMOTE)
# =========================================================
def apply_smote_if_needed(le: LabelEncoder, X_train, y_train,
                          min_rows_per_class=MIN_ROWS_PER_CLASS,
                          random_state=None):
    """
    Oversample the TRAINING split only, and only for classes whose sample
    count is below `min_rows_per_class`. Classes already at/above the
    threshold are left untouched. Falls back to RandomOverSampler if SMOTE's
    k-NN interpolation cannot run (e.g. a class with a single sample).
    """
    # [SEED] default bound at call time (a default of SEED is frozen at import = 42)
    if random_state is None: random_state = SEED
    y_arr = np.asarray(y_train)
    counts = pd.Series(y_arr).value_counts()
    minority = counts[counts < min_rows_per_class]
    if minority.empty:
        print(f"\nAll classes already have >= {min_rows_per_class} samples -> SMOTE skipped.")
        return X_train, y_arr
    print("\nClass distribution (train split) before balancing " +
          f"({len(minority)} classes < {min_rows_per_class} samples):")
    for cls, cnt in counts.sort_index().items():
        cls_name = le.inverse_transform([int(cls)])[0]
        print(f"\tclass {cls:2d} ({cls_name}): {cnt}")    
    # Only target the under-represented classes
    sampling_strategy = {int(cls): int(min_rows_per_class) for cls in minority.index}
    # k_neighbors must be < number of samples in the smallest targeted class
    k_neighbors = max(1, min(5, int(minority.min()) - 1))
    try:
        smote = SMOTE(sampling_strategy=sampling_strategy,
            k_neighbors=k_neighbors, random_state=random_state)
        X_res, y_res = smote.fit_resample(X_train, y_arr)
    except ValueError as e:
        print(f"\nSMOTE failed ({e}); falling back to RandomOverSampler.")
        ros = RandomOverSampler(sampling_strategy=sampling_strategy,
            random_state=random_state)
        X_res, y_res = ros.fit_resample(X_train, y_arr)
    print("\nClass distribution after balancing:")
    for cls, cnt in pd.Series(y_res).value_counts().sort_index().items():
        cls_name = le.inverse_transform([int(cls)])[0]
        print(f"\tclass {cls:2d} ({cls_name}): {cnt}")

    return X_res, y_res


# =========================================================
# TORCH MODELS
# =========================================================

class CNN(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, num_classes)
        )
    def forward(self, x):
        x = x.unsqueeze(1)  # (B, 1, F)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x).squeeze(-1)
        return self.fc(x)     
    
class LSTM(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_size, 64, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(64, num_classes)
    def forward(self, x):
        x = x.unsqueeze(1)
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.fc(out)
    
    
class Transformer(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.embedding = nn.Linear(input_dim, 128)
        encoder_layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, 
            dim_feedforward=256, dropout=0.2, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.norm = nn.LayerNorm(128)
        self.fc = nn.Linear(128, num_classes)
    def forward(self, x):
        x = self.embedding(x).unsqueeze(1)  # (B, 1, 128)
        x = self.transformer(x).squeeze(1)
        x = self.norm(x)
        return self.fc(x)
    
    
class ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim)
        )
    def forward(self, x):
        return F.relu(x + self.net(x))
    
class ResNet(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.fc_in = nn.Linear(input_dim, 128)
        self.block1 = ResBlock(128)
        self.block2 = ResBlock(128)
        self.block3 = ResBlock(128)
        self.fc_out = nn.Linear(128, num_classes)
    def forward(self, x):
        x = F.relu(self.fc_in(x))
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.fc_out(x)
    
    
class DenseBlock(nn.Module):
    def __init__(self, in_dim, growth=64):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(in_dim, growth), nn.ReLU())
        self.growth = growth
    def forward(self, x):
        out = self.fc(x)
        return torch.cat([x, out], dim=1)
    
class DenseNet(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.fc_in = nn.Linear(input_dim, 64)
        self.block1 = DenseBlock(64, 64)     
        self.block2 = DenseBlock(128, 64)   
        self.block3 = DenseBlock(192, 64)    
        self.fc_out = nn.Linear(256, num_classes)
    def forward(self, x):
        x = F.relu(self.fc_in(x))
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.fc_out(x)
    
    
SAVE_PLOTS = True   # switched off inside LOAFO / HPO loops


def train_torch(dataset_name, model, train_loader, epochs=NB_EPOCHES, 
                val_loader=None, patience=7, lr=0.001):
    name = f"{model.__class__.__name__}"
    device = DEVICE
    model.to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    # Store losses
    train_losses = []
    val_losses = []

    with tqdm(range(epochs), desc=f"{dataset_name}: {name} Training") as pbar:
        for e in pbar:
            # Training
            model.train()
            total = 0.0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                out = model(xb)
                loss = loss_fn(out, yb)
                loss.backward()
                opt.step()
                total += loss.item()
                
            avg_loss = total / len(train_loader)
            train_losses.append(avg_loss)
            postfix = {"epoch": e + 1, "loss": f"{avg_loss:.4f}"}               
            # Validation
            if val_loader is not None:
                model.eval()
                val_total = 0.0
                with torch.no_grad():
                    for xb, yb in val_loader:
                        xb, yb = xb.to(device), yb.to(device)
                        val_total += loss_fn(model(xb), yb).item()

                val_loss = val_total / len(val_loader)
                val_losses.append(val_loss)
                postfix["val_loss"] = f"{val_loss:.4f}"
                if val_loss < best_val - 1e-4:
                    best_val = val_loss
                    best_state = copy.deepcopy(model.state_dict())
                    bad_epochs = 0
                else:  bad_epochs += 1
                pbar.set_postfix(**postfix)
                if bad_epochs >= patience:
                    print(f"  [early stop] {name}: no val improvement"
                          f" for {patience} epochs (epoch {e+1}/{epochs})")
                    break
            else: pbar.set_postfix(**postfix)
    # Restore best model
    if best_state is not None: model.load_state_dict(best_state)
    if not SAVE_PLOTS: return model
    # Plot losses
    plt.figure(figsize=MINSIZE)
    plt.plot(range(1, len(train_losses)+1), train_losses, label="Training Loss", linewidth=2)
    if len(val_losses) > 0:
        plt.plot(range(1, len(val_losses)+1), val_losses, label="Validation Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title(f"{name} Learning Curve")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    path_out = os.path.join(OUT_DIR, f"{dataset_name}_{name}_Loss_Curve.jpg")
    plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
    plt.show()

    return model

# =========================================================
# META-LEARNERS
# Reptile / MAML / FOMAML / Meta-SGD / ANIL / BOIL / ProtoNet
# =========================================================

class MetaMLP(nn.Module):
    """MLP backbone split into body (feature extractor) + head (classifier),
    with a *functional* forward so gradient-based meta-learners can run the
    inner loop on fast weights without touching the module parameters."""
    def __init__(self, input_size, num_classes, hidden=META_HIDDEN):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(input_size, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x, params=None):
        if params is None: return self.head(self.body(x))
        x = F.relu(F.linear(x, params["body.0.weight"], params["body.0.bias"]))
        x = F.relu(F.linear(x, params["body.2.weight"], params["body.2.bias"]))
        return F.linear(x, params["head.weight"], params["head.bias"])


class GradientMetaLearner(nn.Module):
    """Unified gradient-based meta-learner. Supported algorithms:

    - MAML     : second-order bi-level optimization (Finn et al., 2017)
    - FOMAML   : first-order approximation of MAML
    - Meta-SGD : learnable per-parameter inner learning rates (Li et al., 2017)
    - ANIL     : inner loop adapts the classification head only (Raghu et al., 2020)
    - BOIL     : inner loop adapts the body only, head frozen (Oh et al., 2021)
    - Reptile  : iterated SGD + parameter interpolation (Nichol et al., 2018)
    """
    SECOND_ORDER = ("MAML", "Meta-SGD")   # others use first-order inner grads

    def __init__(self, input_size, num_classes, algo="MAML", hidden=META_HIDDEN):
        super().__init__()
        self.net = MetaMLP(input_size, num_classes, hidden)
        self.algo = algo
        if algo == "Meta-SGD":
            # one learnable learning rate per parameter tensor element
            self.inner_lrs = nn.ParameterDict({
                k.replace(".", "__"): nn.Parameter(torch.full_like(p, INNER_LR))
                for k, p in self.net.named_parameters()
            })

    def forward(self, x):
        return self.net(x)

    def _inner_lr(self, key):
        if self.algo == "Meta-SGD":
            return self.inner_lrs[key.replace(".", "__")]
        return INNER_LR

    def _frozen(self, key):
        """Which parameters the inner loop must NOT update."""
        if self.algo == "ANIL": return not key.startswith("head")
        if self.algo == "BOIL": return key.startswith("head")
        return False

    def adapted_params(self, xs, ys, steps=INNER_STEPS, create_graph=False):
        """Run the inner loop on (xs, ys) and return fast weights."""
        params = OrderedDict(self.net.named_parameters())
        for _ in range(steps):
            loss = F.cross_entropy(self.net(xs, params), ys)
            grads = torch.autograd.grad(loss, list(params.values()),
                                        create_graph=create_graph)
            params = OrderedDict(
                (k, p if self._frozen(k) else p - self._inner_lr(k) * g)
                for (k, p), g in zip(params.items(), grads)
            )
        return params

    def bake(self, params):
        """Write fast weights into the module (deployment-time adaptation)."""
        with torch.no_grad():
            for k, p in self.net.named_parameters():
                p.copy_(params[k].detach())


class ProtoNet(nn.Module):
    """Prototypical Network (Snell et al., 2017). Deployment prototypes are
    stored in a buffer so forward(x) returns -squared-distance logits and the
    model behaves like any other torch classifier in the pipeline."""
    def __init__(self, input_size, num_classes, hidden=META_HIDDEN, emb_dim=META_HIDDEN):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, emb_dim),
        )
        self.num_classes = num_classes
        self.register_buffer("prototypes", torch.zeros(num_classes, emb_dim))

    def forward(self, x):
        z = self.encoder(x)
        return -torch.cdist(z, self.prototypes) ** 2


# ---------------- Episodic task sampling ----------------

def make_class_index(y_t: torch.Tensor) -> dict:
    """Precompute {class -> sample indices} once per dataset (fast episodes)."""
    y_np = y_t.numpy()
    return {int(c): np.where(y_np == c)[0] for c in np.unique(y_np)}


def sample_episode(X_t, y_t, class_idx, rng, k_shot, n_way=N_WAY, q_query=Q_QUERY):
    """Sample an N-way K-shot episode with global labels."""
    classes = list(class_idx.keys())
    n_way = min(n_way, len(classes))
    chosen = rng.choice(classes, size=n_way, replace=False)
    sup, qry = [], []
    need = k_shot + q_query
    for c in chosen:
        idx = class_idx[c]
        pick = rng.choice(idx, size=need, replace=len(idx) < need)
        sup.extend(pick[:k_shot]); qry.extend(pick[k_shot:])
    sup, qry = np.array(sup), np.array(qry)
    return (X_t[sup].to(DEVICE), y_t[sup].to(DEVICE),
            X_t[qry].to(DEVICE), y_t[qry].to(DEVICE))


def balanced_support(X_t, y_t, class_idx, rng, per_class=ADAPT_SHOTS):
    """Balanced support set over ALL classes for the final adaptation."""
    idx = np.concatenate([
        rng.choice(ci, size=min(len(ci), per_class), replace=False)
        for ci in class_idx.values()
    ])
    return X_t[idx].to(DEVICE), y_t[idx].to(DEVICE)


# ---------------- Meta-training routines ----------------
def plot_meta_loss(dataset_name, model_name, losses, title, n_points=50):
    if not SAVE_PLOTS: return
    plt.figure(figsize=MINSIZE)  
    if len(losses) > n_points:
       bins = np.array_split(np.asarray(losses), n_points)
       losses_plot = np.array([b.mean() for b in bins])
       x = np.array([b[0] for b in np.array_split(np.arange(len(losses)), n_points)])
    else:
       losses_plot = np.asarray(losses)
       x = np.arange(len(losses))    
    plt.plot(x, losses_plot, linewidth=2)
    plt.xlabel("Episode")
    plt.ylabel("Meta Loss")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    path_out = os.path.join(OUT_DIR, f"{dataset_name}_{model_name}_Loss_Curve.jpg")
    plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
    plt.show()
    
def train_maml_family(dataset_name, model: GradientMetaLearner, X_t, y_t, class_idx, rng, k_shot,
                      episodes=META_EPISODES):
    meta_opt = optim.Adam(model.parameters(), lr=META_LR)
    second_order = model.algo in GradientMetaLearner.SECOND_ORDER
    model.train()
    loss_history = []
    model_name = f"{model.algo}_{k_shot}-shot"
    with tqdm(range(episodes), desc=f"{dataset_name}: {model_name} Meta-Training",
              leave=False) as pbar:
        for ep in pbar:
            meta_opt.zero_grad()
            total = 0.0
            for _ in range(META_BATCH_TASKS):
                xs, ys, xq, yq = sample_episode(X_t, y_t, class_idx, rng, k_shot)
                fast = model.adapted_params(xs, ys,create_graph=second_order)
                loss = F.cross_entropy(model.net(xq, fast), yq)
                (loss / META_BATCH_TASKS).backward()
                total += loss.item()

            meta_opt.step()
            avg_loss = total / META_BATCH_TASKS
            loss_history.append(avg_loss)
            pbar.set_postfix(meta_loss=f"{avg_loss:.4f}")

    plot_meta_loss(dataset_name, model_name, loss_history, f"{model_name} Meta-Training Loss")
    return model


def train_reptile(dataset_name, model: GradientMetaLearner, X_t, y_t, class_idx, rng, k_shot,
                  episodes=META_EPISODES):
    model.train()
    loss_history = []
    model_name = f"{model.algo}_{k_shot}-shot"
    with tqdm(range(episodes), desc=f"{dataset_name}: {model_name} Meta-Training", leave=False) as pbar:
        for ep in pbar:
            xs, ys, xq, yq = sample_episode(X_t, y_t, class_idx, rng, k_shot)
            x_task = torch.cat([xs, xq])
            y_task = torch.cat([ys, yq])
            fast = copy.deepcopy(model.net)
            opt = optim.SGD(fast.parameters(), lr=INNER_LR)
            for _ in range(INNER_STEPS):
                opt.zero_grad()
                loss = F.cross_entropy(fast(x_task), y_task)
                loss.backward()
                opt.step()

            with torch.no_grad():
                for p, fp in zip(model.net.parameters(), fast.parameters()):
                    p.add_(REPTILE_EPS * (fp - p))
            loss_history.append(loss.item())
            pbar.set_postfix(task_loss=f"{loss.item():.4f}")

    plot_meta_loss(dataset_name, model_name, loss_history, f"{model_name} Meta-Training Loss")
    return model


def train_protonet(dataset_name, model: ProtoNet, X_t, y_t, class_idx, rng, k_shot,
                   episodes=META_EPISODES):
    opt = optim.Adam(model.parameters(), lr=META_LR)
    model.train()
    loss_history = []
    model_name = f"ProtoNet_{k_shot}-shot"
    with tqdm(range(episodes), desc=f"{dataset_name}: {model_name} Meta-Training", leave=False) as pbar:
        for ep in pbar:
            xs, ys, xq, yq = sample_episode(X_t, y_t, class_idx, rng, k_shot)
            classes = torch.unique(ys)
            zs = model.encoder(xs)
            zq = model.encoder(xq)
            protos = torch.stack([zs[ys == c].mean(0) for c in classes])
            logits = -torch.cdist(zq, protos) ** 2
            y_map = torch.searchsorted(classes, yq)
            opt.zero_grad()
            loss = F.cross_entropy(logits, y_map)
            loss.backward()
            opt.step()
            loss_history.append(loss.item())
            pbar.set_postfix(proto_loss=f"{loss.item():.4f}")
    # Deployment prototypes (only when PROTO_FULL_PROTOTYPES; otherwise they are
    # computed from the 50-shot support set in train_meta -- [META])
    if PROTO_FULL_PROTOTYPES:
        model.eval()
        with torch.no_grad():
            for c, ci in class_idx.items():
                embs = []
                for start in range(0, len(ci), 4096):
                    xb = X_t[ci[start:start + 4096]].to(DEVICE)
                    embs.append(model.encoder(xb))
                model.prototypes[c] = torch.cat(embs).mean(0)

    plot_meta_loss(dataset_name, model_name, loss_history, f"{model_name} Meta-Training Loss")
    return model


def train_meta(dataset_name, model, X_train_sc, y_train, k_shot, episodes=META_EPISODES,
               support=None):
    """Meta-train episodically, then adapt to the full (all-classes) task so
    the model can be evaluated/explained like any other classifier.

    X_train_sc / y_train : flows used for episode sampling (REAL pre-SMOTE
        flows when META_USE_REAL) -- [META]
    support : optional (X_support, y_support) numpy arrays for the final
        adaptation; by default ADAPT_SHOTS flows per class are drawn from
        X_train_sc. Used by the LOAFO protocol.
    Episodes use GLOBAL labels with a C-way head (no re-indexing);
    N-way = min(N_WAY, number of classes), i.e. 2-way on binary datasets.
    """
    rng = np.random.default_rng(SEED)
    X_t = torch.tensor(X_train_sc, dtype=torch.float32)
    y_t = torch.tensor(np.asarray(y_train), dtype=torch.long)
    class_idx = make_class_index(y_t)
    model.to(DEVICE)

    if support is None:
        xs, ys = balanced_support(X_t, y_t, class_idx, np.random.default_rng(SEED + 1))
    else:
        xs = torch.tensor(support[0], dtype=torch.float32).to(DEVICE)
        ys = torch.tensor(np.asarray(support[1]), dtype=torch.long).to(DEVICE)

    if isinstance(model, ProtoNet):
        model = train_protonet(dataset_name, model, X_t, y_t, class_idx, rng, k_shot, episodes)
        if not PROTO_FULL_PROTOTYPES:
            model.eval()
            with torch.no_grad():
                z = model.encoder(xs)
                for c in torch.unique(ys):
                    model.prototypes[int(c)] = z[ys == c].mean(0)
        return model

    if model.algo == "Reptile":
        model = train_reptile(dataset_name, model, X_t, y_t, class_idx, rng, k_shot, episodes)
    else:
        model = train_maml_family(dataset_name, model, X_t, y_t, class_idx, rng, k_shot, episodes)

    # ----- Final adaptation on a balanced all-classes support set -----
    if model.algo == "Reptile":
        opt = optim.SGD(model.net.parameters(), lr=INNER_LR)
        for _ in range(ADAPT_STEPS):
            opt.zero_grad()
            F.cross_entropy(model.net(xs), ys).backward()
            opt.step()
    else:
        # algorithm-consistent adaptation (ANIL: head only, BOIL: body only,
        # Meta-SGD: learned per-parameter LRs), baked into the module weights
        fast = model.adapted_params(xs, ys, steps=ADAPT_STEPS, create_graph=False)
        model.bake(fast)
    model.eval()
    return model


def get_predict_fn(model, model_name=None):
    # [FAIL] decide on the object type, not on the name: the first version
    # passed names such as "MAML (5-shot)" that matched neither list.
    if isinstance(model, nn.Module):
        def predict_fn(x):
            if isinstance(x, np.ndarray):
                x = torch.tensor(x, dtype=torch.float32)
            x = x.to(DEVICE)
            model.to(DEVICE)
            model.eval()
            with torch.no_grad():
                return torch.softmax(model(x), dim=1).cpu().numpy()
        return predict_fn
    else:
        return model.predict_proba


def evaluate_model(model, model_name, X, y_true, is_torch=False):
    if is_torch:
        X_tensor = torch.tensor(X, dtype=torch.float32).to(DEVICE)
        model = model.to(DEVICE)
        model.eval()
        with torch.no_grad():
            out = model(X_tensor)
            y_prob = torch.softmax(out, dim=1).detach().cpu().numpy()
            y_pred = np.argmax(y_prob, axis=1)
    else:
        y_pred = model.predict(X)
        y_prob = model.predict_proba(X)

    # roc_auc_score expects a 1-D probability vector for binary problems
    if y_prob.shape[1] == 2:
        auc_val = roc_auc_score(y_true, y_prob[:, 1])
    else:
        auc_val = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')

    metrics = {
        'acc': accuracy_score(y_true, y_pred),
        'auc': float(auc_val),
        'precision': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='macro', zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'cohen_kappa': float(cohen_kappa_score(y_true, y_pred))
    }
    return y_pred, y_prob, metrics


# =========================================================
# Visualization Functions
# =========================================================
def plot_data_distribution(dataset_name, X, y,  tr_idx, va_idx, te_idx, le:LabelEncoder, 
                           isML=False):    
    print("plot_data_distribution()...")    
    if not isML:
        y_tr = np.asarray(y)[tr_idx]
        y_va = np.asarray(y)[va_idx]
        y_te = np.asarray(y)[te_idx]
        y_combined = np.concatenate([y_tr, y_va, y_te])
        to = len(y_combined)
        datasets = {f"Train ({100*len(y_tr)/to:.0f}%)": y_tr, 
                    f"Validation ({100*len(y_va)/to:.0f}%)": y_va, 
                    f"Test ({100*len(y_te)/to:.0f}%)": y_te}
    else:
        tr_va_idx = np.concatenate([tr_idx, va_idx])
        y_tr = np.asarray(y)[tr_va_idx]
        y_te = np.asarray(y)[te_idx]
        y_combined = np.concatenate([y_tr, y_te])
        to = len(y_combined)
        datasets = {f"Train ({100*len(y_tr)/to:.0f}%)": y_tr, 
                    f"Test ({100*len(y_te)/to:.0f}%)": y_te}            
    colors = sns.color_palette("tab10", n_colors=50)
    try:
        fig, ax = plt.subplots(figsize=FIGSIZE)
        classes = sorted(np.unique(np.concatenate(list(datasets.values()))))
        class_counts = {
            le.classes_[cls]: [np.sum(dataset == cls) for dataset in datasets.values()]
            for cls in classes
        }
        legend_labels = {label: f"{label} ({sum(counts)})" for label, counts in class_counts.items()}
        bottom = np.zeros(len(datasets))
        for (label, counts), color in zip(class_counts.items(), colors):
            ax.bar(list(datasets.keys()),counts,bottom=bottom,color=color,label=legend_labels[label])
            bottom += counts        
        ax.set_xticks(list(range(len(datasets))))
        ax.set_ylabel("Number of samples")
        ax.legend(title="Labels".title(), loc="upper right")
        path_out = os.path.join(OUT_DIR, f"{dataset_name}_Dataset_splits.jpg")
        plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
        plt.show()
    except Exception as e: print(f"Could not plot figure: {e}")

    try:
        fig, ax = plt.subplots(figsize=FIGSIZE)
        classes = sorted(np.unique(y_combined))
        filtered_map = {cls: le.classes_[cls] for cls in classes}
        diagnosis_counts = [np.count_nonzero(y_combined == cls) for cls in classes]
        legend_labels = [f"{filtered_map[i]} ({count})" for i, count in zip(filtered_map.keys(), diagnosis_counts)]
        def make_autopct(values):
            def my_autopct(pct): return ""
            return my_autopct
        wedges, texts, autotexts = ax.pie(diagnosis_counts,                                           
            autopct=make_autopct(diagnosis_counts), colors=colors, startangle=270)
        ax.legend( wedges, legend_labels, title="Labels".title(), 
            loc="center left", bbox_to_anchor=(0.8, 0.5))
        plt.tight_layout()
        ax.set_aspect('equal')
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        path_out = os.path.join(OUT_DIR, f"{dataset_name}_Distribution.jpg")
        plt.savefig(path_out, dpi=600, format="jpg", bbox_inches='tight', facecolor='white')
        plt.show()
    except Exception as e: print(f"Could not plot figure: {e}")
    
    

def plot_dataset_heatmap(dataset_name, X, y, y_labels, feature_names, max_features=10):
    print("plot_dataset_heatmap()...")
    try:
        status = '__label__'
        dff = pd.DataFrame(X, columns=feature_names)
        if pd.api.types.is_numeric_dtype(y): dff[status] = y
        else: dff[status] = pd.factorize(y)[0]
        corr_target = (dff.corr(numeric_only=True)[status].abs() .drop(status).sort_values(ascending=False))
        plot_features = corr_target.index[:min(max_features, len(corr_target))]
        corr = dff[plot_features].corr()
        plt.figure(figsize=MAXSIZE)
        sns.heatmap(corr, cmap="seismic", center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8} )
        plt.title("Feature Correlation Heatmap")
        plt.xticks(rotation=60, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        path_out = os.path.join(OUT_DIR, f"{dataset_name}_Feature_Correlation_Heatmap.jpg")
        plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
        plt.show()
    except Exception as e: print(f"Could not plot figure: {e}")
    

def plot_anomaly_distribution(dataset_name, scores):
    print("plot_anomaly_distribution() ...")
    try:
        plt.figure(figsize=MINSIZE)
        counts, bins, patches = plt.hist(scores, bins=70, edgecolor="black", alpha=0.9)
        cmap = plt.cm.viridis
        norm = plt.Normalize(counts.min(), counts.max())
        for c, p in zip(counts, patches): p.set_facecolor(cmap(norm(c)))
        plt.axvline(0, color="darkred", linestyle="--", linewidth=2, label="Threshold")
        plt.title("Isolation Forest Anomaly Scores")
        plt.xlabel("Score")
        plt.ylabel("Count")
        plt.grid(alpha=0.2, linestyle="--")
        ax = plt.gca()
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.legend(frameon=False)
        plt.tight_layout()
        path_out = os.path.join(OUT_DIR, f"{dataset_name}_Anomaly_Scores.jpg")
        plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
        plt.show()
    except Exception as e: print(f"Could not plot figure: {e}")
    

def plot_pca_projection(dataset_name, X_test_sc, y_test, le:LabelEncoder):
    print("plot_pca_projection()...")
    try:
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_test_sc)
        plt.figure(figsize=MINSIZE)
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_test, cmap="tab10", alpha=0.7, s=35)
        cbar = plt.colorbar(scatter, ticks=range(len(le.classes_)))
        cbar.ax.set_yticklabels(le.classes_)
        plt.title("PCA Projection – Test Set")
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.tight_layout()
        path_out = os.path.join(OUT_DIR, f"{dataset_name}_PCA_Projection.jpg")
        plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
        plt.show()
    except Exception as e: print(f"Could not plot figure: {e}")
    

def plot_tsne_projection(dataset_name, X_test_sc, y_test, le:LabelEncoder):
    print("plot_tsne_projection()...")
    try:
        perplexity = min(30, max(2, len(X_test_sc) - 1))  # perplexity must be < n_samples
        tsne = TSNE(n_components=2, perplexity=perplexity, random_state=SEED)
        X_tsne = tsne.fit_transform(X_test_sc)
        plt.figure(figsize=MINSIZE)
        scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_test, cmap="tab10", alpha=0.7, s=35)
        cbar = plt.colorbar(scatter, ticks=range(len(le.classes_)))
        cbar.ax.set_yticklabels(le.classes_)
        plt.title("t-SNE Projection – Attack Clusters")
        plt.xlabel("t-SNE Dimension 1")
        plt.ylabel("t-SNE Dimension 2")
        plt.tight_layout()
        path_out = os.path.join(OUT_DIR, f"{dataset_name}_t-SNE_Projection.jpg")
        plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
        plt.show()
    except Exception as e: print(f"Could not plot figure: {e}")
    
    
def plot_confusion_matrix(dataset_name, y_test, y_pred, classes, model_name):
    print(f"\t plot_confusion_matrix({model_name})...")
    try:
        plt.figure(figsize=FIGSIZE)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap( cm, annot=True, fmt="d", cmap="icefire", xticklabels=classes,
            yticklabels=classes, cbar=True, linewidths=0.5, linecolor="gray")
        plt.title(f"Confusion Matrix ({model_name})")
        plt.xlabel("Predicted")
        plt.xticks(rotation=60, ha="right")
        plt.ylabel("True")
        plt.tight_layout()
        path_out = os.path.join(OUT_DIR, f"{dataset_name}_Confusion_Matrix_{model_name}.jpg")
        plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
        plt.show()
    except Exception as e: print(f"Could not plot figure: {e}")
    

def plot_multiclass_roc(dataset_name, y_test, y_prob, classes, model_name):
    print(f"\t plot_multiclass_roc({model_name})...")
    try:
        y_test_bin = label_binarize(y_test, classes=np.unique(y_test))
        plt.figure(figsize=MINSIZE)
        for i, cls in enumerate(classes):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
            plt.plot(fpr, tpr, label=f"{cls} (AUC={auc(fpr, tpr):.3f})")
        plt.plot([0, 1], [0, 1], 'k--', alpha=0.6)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"Multiclass ROC One-vs-Rest ({model_name})")
        plt.legend(title="Attack_type".title(), loc="lower right", fontsize=9)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        path_out = os.path.join(OUT_DIR, f"{dataset_name}_Multiclass_ROC_{model_name}.jpg")
        plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
        plt.show()
    except Exception as e: print(f"Could not plot figure: {e}")
    

def plot_feature_importance(dataset_name, model, model_name, feature_names, X_sample=None, predict_fn=None):
    print(f"\t plot_feature_importance({model_name})...")
    try:
        importances = None
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_).flatten()
        else:
            if X_sample is None:
                print("X_sample required for CNN/LSTM feature importance.")
                return
            if predict_fn is None: 
                predict_fn = get_predict_fn(model, model_name)
            base_pred = predict_fn(X_sample).mean()
            importances = np.zeros(X_sample.shape[1])
            for i in range(X_sample.shape[1]):
                X_perm = X_sample.copy()
                np.random.shuffle(X_perm[:, i])
                perm_pred = predict_fn(X_perm).mean()
                importances[i] = abs(base_pred - perm_pred)
        importances = np.array(importances)
        if importances is None or len(importances) == 0:
            print("No importances computed.")
            return
        idx = np.argsort(importances)[-N_TOP_FEATURES_SHOW:]
        vals = importances[idx]
        names = np.array(feature_names)[idx]
        norm = plt.Normalize(vals.min(), vals.max())
        colors = plt.cm.viridis_r(norm(vals))
        plt.figure(figsize=FIGSIZE)
        plt.barh(range(len(idx)), vals, color=colors, edgecolor="black", alpha=0.9)
        plt.yticks(range(len(idx)), names)
        plt.title(f"Feature Importance ({model_name})")
        plt.grid(axis="x", linestyle="--", alpha=0.3)
        plt.xlabel("Score")
        plt.ylabel("Importance")
        plt.tight_layout()
        path_out = os.path.join(OUT_DIR, f"{dataset_name}_Feature_Importance_{model_name}.jpg")
        plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
        plt.show()
    except Exception as e: print(f"Could not plot figure: {e}")    


def plot_explanation_xai(dataset_name, shap_values, X_test, lime_exp, model_name, 
                         sample_idx=0, class_idx=None):
    print(f"\t plot_explanation_xai({model_name})...")
    try:
        # 1) SHAP 
        if shap_values is not None and X_test is not None:
            try:
                if isinstance(shap_values, list):
                    if class_idx is None: class_idx = 0
                    shap_val = shap_values[class_idx][sample_idx]
                elif len(shap_values.shape) == 3:
                    if class_idx is None: class_idx = 0
                    shap_val = shap_values[sample_idx, :, class_idx]
                else: shap_val = shap_values[sample_idx]
                feature_names = X_test.columns.tolist()
                #feature_values = X_test.iloc[sample_idx].values
                idx = np.argsort(np.abs(shap_val))[::-1][:N_TOP_FEATURES_SHOW]
                shap_val = shap_val[idx]
                max_val = np.max(np.abs(shap_val))
                if max_val != 0: shap_val_norm = shap_val / max_val
                else: shap_val_norm = shap_val
                #labels = np.array([f"{f} <= {v:.3f}" for f, v in zip(feature_names, feature_values)])[idx]
                feature_names_sel = np.array(feature_names)[idx]
                labels = np.array([f"{f} <= {v:.3f}" for f, v in zip(feature_names_sel, shap_val_norm)])
                colors = ["green" if v > 0 else "red" for v in shap_val_norm]
                plt.figure(figsize=FIGSIZE)
                plt.barh(range(len(shap_val_norm)), shap_val_norm, color=colors, alpha=0.9)#edgecolor="black", 
                plt.yticks(range(len(shap_val_norm)), labels)
                plt.gca().invert_yaxis()
                plt.axvline(0, color="black", linewidth=1)
                plt.title(f"SHAP Explanation ({model_name})")
                plt.grid(axis="x", linestyle="--", alpha=0.3)
                plt.tight_layout()
                path_out = os.path.join(OUT_DIR, f"{dataset_name}_SHAP_Explanation_{model_name}.jpg")
                plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
                plt.show()
            except Exception as e: print(f"SHAP Explanation failed: {e}")
        # 2) LIME 
        if lime_exp is not None:
            try:
                fig = lime_exp.as_pyplot_figure()
                fig.set_size_inches(FIGSIZE)
                plt.axvline(0, color="black", linewidth=1)
                plt.title(f"LIME Explanation ({model_name})")
                plt.grid(axis="x", linestyle="--", alpha=0.3)
                plt.tight_layout()
                path_out = os.path.join(OUT_DIR, f"{dataset_name}_LIME_Explanation_{model_name}.jpg")
                plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
                plt.show()
            except Exception as e: print(f"LIME Explanation failed: {e}")
    except Exception as e: print(f"Explanation plotting failed : {e}")
        
        
def plot_feature_importance_xai(dataset_name, model_name, X_test=None, shap_values=None,
                                lime_exp=None, feature_names=None, class_names=None):
    print(f"\t plot_feature_importance_xai({model_name})...")
    try:
        # SHAP Feature Importance
        if shap_values is not None and X_test is not None:
            label_map = dict(enumerate(class_names)) if class_names else {}
            if isinstance(shap_values, list):
                class_names = [label_map.get(i, f"Class {i}") for i in range(len(shap_values))]
            elif len(np.array(shap_values).shape) == 3:
                class_names = [label_map.get(i, f"Class {i}") for i in range(np.array(shap_values).shape[2])]
            else: class_names = []
            shap.summary_plot(shap_values,X_test.iloc[:np.asarray(shap_values).shape[0]],plot_type="bar",
                class_names=class_names,max_display=N_TOP_FEATURES_SHOW,show=False)
            plt.gcf().set_size_inches(FIGSIZE)
            ax = plt.gcf().axes[0]
            if class_names:
                ax.legend(title="Attack_type".title(),loc="lower right",bbox_to_anchor=(1.1, 0))
            ax.set_xlabel('mean(|SHAP value|)')
            plt.title(f"SHAP Feature Importance ({model_name})")
            plt.tight_layout()
            path_out = os.path.join(OUT_DIR, f"{dataset_name}_SHAP_Feature_Importance_{model_name}.jpg")
            plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
            plt.show()
        # LIME Feature Importance
        if lime_exp is not None:
            lime_list = lime_exp.as_list()
            names = [x[0] for x in lime_list]
            vals = np.array([abs(x[1]) for x in lime_list])
            idx = np.argsort(vals)
            vals = vals[idx]
            names = np.array(names)[idx]
            norm = plt.Normalize(vals.min(), vals.max())
            colors = plt.cm.viridis_r(norm(vals))
            plt.figure(figsize=FIGSIZE)
            plt.barh(range(len(vals)),vals,color=colors,edgecolor="black",alpha=0.9)
            plt.yticks(range(len(vals)), names)
            plt.title(f"LIME Feature Importance ({model_name})")
            plt.xlabel("Importance")
            plt.grid(axis="x", linestyle="--", alpha=0.3)
            plt.tight_layout()
            path_out = os.path.join(OUT_DIR,f"{dataset_name}_LIME_Importance_{model_name}.jpg")
            plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
            plt.show()
    except Exception as e: print(f"Feature importance plotting failed : {e}")
    

def plot_beeswarm_xai(dataset_name, model_name,X_test=None,shap_values=None,lime_explainer=None,
                      X_test_sc=None,predict_fn=None,n_samples=100):
    print(f"\t plot_beeswarm_xai({model_name})...")
    try:
        # SHAP Beeswarm
        if shap_values is not None and X_test is not None:
            if isinstance(shap_values, list): shap_arr = np.stack(shap_values, axis=2)
            else: shap_arr = np.array(shap_values) 
            if shap_arr.ndim == 3: shap_arr = shap_arr.mean(axis=2) 
            n_samples_shap = min(len(shap_arr), len(X_test))
            shap_arr = shap_arr[:n_samples_shap]
            X_plot = X_test.iloc[:n_samples_shap] 
            if shap_arr.shape[0] != X_plot.shape[0]:
                print(f"SHAP mismatch: {shap_arr.shape} vs {X_plot.shape}")
            else:
                shap.summary_plot(shap_arr, X_plot, plot_type="dot",
                    max_display=N_TOP_FEATURES_SHOW, show=False ) 
                plt.gcf().set_size_inches(TALSIZE)
                plt.title(f"SHAP Beeswarm ({model_name})") 
                path_out = os.path.join(OUT_DIR, f"{dataset_name}_SHAP_Beeswarm_{model_name}.jpg")
                plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
                plt.show()
        # LIME Beeswarm (SHAP-style conversion)
        if lime_explainer is not None and X_test_sc is not None and predict_fn is not None:
            n_samples_lime = min(n_samples, len(X_test_sc))
            feature_names = X_test.columns.tolist()
            lime_matrix = []
            for i in range(n_samples_lime):
                try:
                    exp = lime_explainer.explain_instance(X_test_sc[i],predict_fn,
                        num_features=len(feature_names))
                    exp_dict = dict(exp.as_list())
                    row = np.zeros(len(feature_names))
                    for j, feat in enumerate(feature_names):
                        for k, v in exp_dict.items():
                            if feat in k:
                                row[j] = v
                                break
                    lime_matrix.append(row)
                except Exception as e: print(f"Skipping sample {i}: {e}")
            if len(lime_matrix) == 0:
                print("No LIME explanations collected")
            else: 
                lime_arr = np.array(lime_matrix)
                # SHAP-style beeswarm transformation
                shap.summary_plot(lime_arr,X_test.iloc[:len(lime_arr)],plot_type="dot",
                    max_display=N_TOP_FEATURES_SHOW,show=False)
                plt.gcf().set_size_inches(TALSIZE)
                plt.title(f"LIME Beeswarm ({model_name})")
                path_out = os.path.join(OUT_DIR,f"{dataset_name}_LIME_Beeswarm_{model_name}.jpg")
                plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
                plt.show()
    except Exception as e: print(f"Beeswarm plotting failed : {e}")
        
        
def plot_waterfall_xai(dataset_name, model_name, X_test=None, y_test=None, le=None, idx=0,
                       shap_values=None, lime_exp=None, X_test_sc=None, 
                       predict_fn=None):
    print(f"\t plot_waterfall_xai({model_name})...")
    try:
        # TRUE LABEL
        true_label = None
        if y_test is not None:
            try:
                y_val = y_test.iloc[idx] if hasattr(y_test, "iloc") else y_test[idx]
                true_label = le.inverse_transform([y_val])[0] if le else y_val
            except:true_label = None

        if X_test is None:
            print("X_test is None")
            return
        feature_names = list(X_test.columns)
        # SHAP WATERFALL
        if shap_values is not None:
            try:
                shap_array = shap_values
                if isinstance(shap_array, list):shap_array = shap_array[0]
                shap_array = np.array(shap_array)
                if shap_array.ndim == 3:shap_array = shap_array[:, :, 0]
                shap_val = shap_array[idx]
                x_sample = X_test.iloc[idx].values
                base_val = 0.0
                if hasattr(shap_values, "base_values"):
                    base_val = shap_values.base_values
                    if isinstance(base_val, dict):base_val = list(base_val.values())[0]
                base_val = float(np.array(base_val).ravel()[0])
                min_len = min(len(shap_val), len(x_sample), len(feature_names))
                shap_val = shap_val[:min_len]
                x_sample = x_sample[:min_len]
                fn = feature_names[:min_len]
                exp = shap.Explanation(values=shap_val,base_values=base_val,
                                       data=x_sample,feature_names=fn)
                shap.plots.waterfall(exp, max_display=N_TOP_FEATURES_SHOW, show=False)
                plt.gcf().set_size_inches(TALSIZE)
                plt.title(f"SHAP Waterfall ({model_name}) | true={true_label}", loc="left")
                plt.tight_layout()
                path_out = os.path.join(OUT_DIR,f"{dataset_name}_SHAP_Waterfall_{model_name}.jpg")
                plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
                plt.show()
            except Exception as e: print(f"SHAP waterfall failed: {e}")
        # LIME WATERFALL
        if lime_exp is not None:
            try:
                exp_list = lime_exp.as_list()
                if not exp_list:
                    print("Empty LIME explanation")
                    return
                lime_dict = dict(exp_list)
                lime_sv = np.zeros(len(feature_names))
                for k, v in lime_dict.items():
                    k_str = str(k).split()[0]  
                    if k_str in feature_names:
                        i = feature_names.index(k_str)
                        lime_sv[i] = v
                # SAFE LIME base value 
                base_val = 0.0
                try:
                    base_val = lime_exp.intercept
                    if isinstance(base_val, dict):base_val = list(base_val.values())[0]
                    elif isinstance(base_val, (list, np.ndarray)):
                        base_val = base_val[0]
                    base_val = float(np.array(base_val).ravel()[0])
                except:
                    try:
                        base_val = np.mean(predict_fn(X_test_sc), axis=0)
                        if isinstance(base_val, (list, np.ndarray)):
                            base_val = np.max(base_val)
                        base_val = float(base_val)
                    except: base_val = 0.0
                # align
                x_sample = X_test.iloc[idx].values
                min_len = min(len(lime_sv), len(x_sample), len(feature_names))
                lime_sv = lime_sv[:min_len]
                x_sample = x_sample[:min_len]
                fn = feature_names[:min_len]
                exp = shap.Explanation(values=lime_sv,base_values=base_val,
                                       data=x_sample,feature_names=fn)
                shap.plots.waterfall(exp, max_display=N_TOP_FEATURES_SHOW, show=False)
                plt.gcf().set_size_inches(TALSIZE)
                plt.title(f"LIME Waterfall ({model_name}) | true={true_label}", loc="left")
                plt.tight_layout()
                path_out = os.path.join(OUT_DIR, f"{dataset_name}_LIME_Waterfall_{model_name}.jpg")
                plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
                plt.show()
            except Exception as e: print(f"LIME waterfall failed: {e}")
    except Exception as e: print(f"Waterfall plotting failed: {e}")  
        
        
def plot_decision_xai(dataset_name, model_name, model=None, X_test=None, X_test_sc=None,
                      shap_values=None, lime_exp=None, sample_idx=0, class_names=None):
    print(f"\t plot_decision_xai({model_name})...")
    try:
        feature_names = X_test.columns.tolist()
        predict_fn = get_predict_fn(model, model_name)
        # Predict class
        pred = predict_fn(X_test_sc[[sample_idx]])
        pred_class = int(np.argmax(pred))
        label_map = dict(enumerate(class_names)) if class_names else {}
        class_name = label_map.get(pred_class, f"Class {pred_class}")
        # SHAP Decision Plot
        if shap_values is not None:
            if isinstance(shap_values, list):
                sv = shap_values[pred_class][sample_idx]
            elif hasattr(shap_values, "shape") and len(shap_values.shape) == 3:
                sv = shap_values[sample_idx, :, pred_class]
            else: sv = shap_values[sample_idx]
            sv = np.array(sv).flatten()
            try:
                if hasattr(shap_values, "base_values"):
                    base = shap_values.base_values
                    if isinstance(base, np.ndarray):
                        base = base[pred_class] if base.ndim > 0 else base
                else:base = 0
            except:base = 0
            base = float(np.array(base).flatten()[0])
            min_len = min(len(sv), len(feature_names))
            sv = sv[:min_len]
            fn = feature_names[:min_len]
            idx = np.argsort(np.abs(sv))[-N_TOP_FEATURES_SHOW:]
            idx = idx[np.argsort(sv[idx])]
            sv = sv[idx]
            fn = np.array(fn)[idx]
            shap.decision_plot(base, sv, feature_names=fn, show=False)
            plt.gcf().set_size_inches(FIGSIZE)
            plt.title(f"SHAP Decision Plot – {class_name} ({model_name})")
            plt.tight_layout()
            path_out = os.path.join(OUT_DIR,f"{dataset_name}_SHAP_Decision_Plot_{model_name}.jpg")
            plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
            plt.show()
        # LIME Decision Plot (SHAP-style)
        if lime_exp is not None:
            exp_list = lime_exp.as_list()
            if len(exp_list) == 0:print("Empty LIME explanation")
            else:
                lime_dict = dict(exp_list)
                lime_sv = np.zeros(len(feature_names))
                for i, feat in enumerate(feature_names):
                    for k in lime_dict:
                        if feat in k:   # match "feature <= value"
                            lime_sv[i] = lime_dict[k]
                try: base = lime_exp.intercept[pred_class]
                except: base = 0.0
                idx = np.argsort(np.abs(lime_sv))[-N_TOP_FEATURES_SHOW:]
                idx = idx[np.argsort(lime_sv[idx])[::-1]]
                sv = lime_sv[idx]
                fn = np.array(feature_names)[idx]
                shap.decision_plot(base, sv, feature_names=fn, show=False)
                plt.gcf().set_size_inches(FIGSIZE)
                plt.title(f"LIME Decision Plot – {class_name} ({model_name})")
                plt.tight_layout()
                path_out = os.path.join(OUT_DIR,f"{dataset_name}_LIME_Decision_Plot_{model_name}.jpg")
                plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
                plt.show()
    except Exception as e: print(f"Decision plotting failed : {e}") 

# =========================================================
# XAI Comparison Plots
# =========================================================
    
def plot_xai_comparison(dataset_name, model_results, flag="ML"):
    print("plot_xai_comparison()...")
    # CONFIG
    metrics = ['Fidelity', 'Stability', 'Sparsity', 'Infidelity',
               'Comprehensiveness', 'Sufficiency']
    methods = ['shap', 'lime']
    perf_metrics = ['accuracy', 'AUC', 'f1_score']
    df = pd.DataFrame(model_results).T
    
    if EXPLAINABILITY: 
        # 1. BAR PLOTS (SHAP vs LIME per metric)       
        for metric in metrics:
            try:
                plt.figure(figsize=MINSIZE)
                x = np.arange(len(df.index))
                width = 0.35
                m = metric.lower()
                shap_col = f"shap_{m}"
                lime_col = f"lime_{m}"
                shap_vals = df[shap_col] if shap_col in df.columns else np.zeros(len(df))
                lime_vals = df[lime_col] if lime_col in df.columns else np.zeros(len(df))
                plt.bar(x - width / 2, shap_vals, width, label=f"SHAP {metric}")
                plt.bar(x + width / 2, lime_vals, width, label=f"LIME {metric}")
                plt.xticks(x, df.index, rotation=45)
                plt.ylabel(f"{metric} (↓ better)")
                plt.title(f"SHAP vs LIME {metric} ({flag} Models)")
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(OUT_DIR, f"{dataset_name}_XAI_{metric}_Comparison_{flag}.jpg"),dpi=600, format="jpg")
                plt.show()
            except Exception as e: print(f"[BAR] {metric} error: {e}")
            
        # 2. LINE PLOTS (ALL METRICS)
        try:
            plt.figure(figsize=MINSIZE)
            line_metrics = [f"{method}_{metric.lower()}"for metric in metrics for method in methods]
            for col in line_metrics:
                if col in df.columns:
                    plt.plot(df.index, df[col], marker='o', label=col)
            plt.xticks(rotation=45)
            plt.ylabel("Score")
            plt.title(f"XAI Metrics Comparison ({flag} Models)")
            plt.grid(alpha=0.3)
            plt.legend(loc="lower right", bbox_to_anchor=(1.0, 0))
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"{dataset_name}_XAI_All_Metrics_{flag}.jpg"),dpi=600, format="jpg")
            plt.show()
        except Exception as e:print(f"[LINE] metrics error: {e}")
        
        # 3. RADAR PLOTS (SHAP / LIME)
        for method in methods:
            try:
                angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
                angles += angles[:1]
                fig, ax = plt.subplots(subplot_kw=dict(polar=True), figsize=MINSIZE)
                for model_name in df.index:
                    values = [df.loc[model_name].get(f'{method}_{metric.lower()}', 0) 
                              for metric in metrics]
                    values += values[:1]
                    ax.plot(angles, values, label=model_name)
                    ax.fill(angles, values, alpha=0.08)
                ax.set_xticks(angles[:-1])
                ax.set_xticklabels([m.capitalize() for m in metrics])
                plt.title(f"{method.upper()} Radar Comparison ({flag} Models)")
                ax.legend(loc="lower right", bbox_to_anchor=(1.4, 0))
                plt.tight_layout()
                plt.savefig(os.path.join(OUT_DIR, f"{dataset_name}_XAI_{method.upper()}_Radar_{flag}.jpg"),dpi=600, format="jpg")
                plt.show()
            except Exception as e: print(f"[RADAR] {method} error: {e}")

    # 4. MODEL PERFORMANCE
    try:
        plt.figure(figsize=MINSIZE)
        for metric in perf_metrics:
            if metric in df.columns:
                plt.plot(df.index, df[metric], marker='o', label=metric)
        plt.xticks(rotation=45)
        plt.ylabel("Score")
        plt.title(f"Model Performance Comparison ({flag})")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"{dataset_name}_Model_Performance_{flag}.jpg"),dpi=600, format="jpg")
        plt.show()
    except Exception as e: print(f"[PERF] error: {e}")
    
    

# =========================================================
# XAI Metrics Functions -- LEGACY (first version, NOT used any more; kept only
# for traceability of the submitted results). See evaluate_explanations().
# =========================================================

def explanation_fidelity(model, model_name=None, shap_explainer=None, shap_values=None,
                        lime_explainer=None, X_sample=None, feature_names=None,
                        num_samples=LIME_SAMPLE_SIZE):
    shap_fidelity = 0.0
    lime_fidelity = 0.0
    # ---------------- SHAP FIDELITY ----------------
    if shap_values is not None and X_sample is not None:
        try:
            predict_fn = get_predict_fn(model, model_name)
            y_prob_model = predict_fn(X_sample)
            if isinstance(shap_values, list):
                shap_sum = np.stack([sv.sum(axis=1) for sv in shap_values], axis=1)
            else: shap_sum = shap_values.sum(axis=1)
            n = min(y_prob_model.shape[0], shap_sum.shape[0])
            y_prob_model = y_prob_model[:n]
            shap_sum = shap_sum[:n]
            if hasattr(shap_explainer, "expected_value"):
                base = np.array(shap_explainer.expected_value)
                if base.ndim == 0:
                    base = np.full(y_prob_model.shape[1], base)
                elif base.shape[0] != y_prob_model.shape[1]:
                    base = np.resize(base, y_prob_model.shape[1])
            else: base = y_prob_model.mean(axis=0)
            y_prob_shap = base + shap_sum
            y_prob_shap = np.clip(y_prob_shap, 1e-8, None)
            y_prob_shap = y_prob_shap / np.sum(y_prob_shap, axis=1, keepdims=True)
            shap_fidelity = np.mean((y_prob_model - y_prob_shap) ** 2)
        except Exception as e: print("SHAP Fidelity failed:", e)
    # ---------------- LIME FIDELITY (FIXED) ----------------
    if lime_explainer is not None and X_sample is not None and feature_names is not None:
        try:
            predict_fn = get_predict_fn(model, model_name)
            errors = []
            n_samples = min(num_samples, len(X_sample))
            for i in range(n_samples):
                instance = X_sample[i]
                lime_exp = lime_explainer.explain_instance(instance, predict_fn,
                    num_features=len(feature_names))
                lime_dict = dict(lime_exp.as_list())
                approx = 0.0
                for j, fname in enumerate(feature_names):
                    weight = 0.0
                    for key in lime_dict:
                        if key.split()[0] == fname:
                            weight = lime_dict[key]
                            break
                    approx += weight * instance[j]
                model_pred = predict_fn(instance.reshape(1, -1))[0]
                if model_pred.shape[0] == 2: approx_pred = np.array([1 - approx, approx])
                else: approx_pred = np.full_like(model_pred, approx / len(model_pred))
                errors.append(np.mean((approx_pred - model_pred) ** 2))
            lime_fidelity = np.mean(errors) if len(errors) > 0 else 0.0
        except Exception as e: print("LIME Fidelity failed:", e)
    return shap_fidelity, lime_fidelity


def sparsity_score(explanations, threshold=0.01):
    try:
        if explanations is None: return 0.0
        explanations = np.array(explanations)
        non_zero = np.sum(np.abs(explanations) > threshold)
        total = explanations.size
        return non_zero / total if total > 0 else 0.0
    except Exception as e:
        print("Sparsity failed:", e)
        return 0.0

def explanation_sparsity(shap_values=None, lime_exp=None, feature_names=None, 
                         X_test_shape=None):    
    shap_sparsity = 0.0
    lime_sparsity = 0.0
    # -------- SHAP Sparsity --------
    if shap_values is not None:
        try:
            if isinstance(shap_values, list): shap_arr = np.stack(shap_values, axis=-1)
            else: shap_arr = np.array(shap_values)
            shap_sparsity = sparsity_score(shap_arr)
        except Exception as e: print(f"SHAP sparsity failed: {e}")
    # -------- LIME Sparsity --------
    if lime_exp is not None:
        try:
            num_features_total = X_test_shape  # pass X_test.shape[1]
            lime_vector = np.zeros(num_features_total)
            for feature, weight in lime_exp.as_list():
                feat_name = feature.split(' ')[0]
                if feature_names is not None and feat_name in feature_names:
                    idx = feature_names.index(feat_name)
                    lime_vector[idx] = weight
            lime_sparsity = sparsity_score(lime_vector)
        except Exception as e: print(f"LIME sparsity failed: {e}")
    return shap_sparsity, lime_sparsity


def explanation_stability(model, model_name, shap_explainer, lime_explainer=None,
                          X_sample=None, noise=0.01, random_state=SEED, lime_samples=LIME_SAMPLE_SIZE):
    shap_stability = 0.0
    lime_stability = 0.0
    np.random.seed(random_state)
    torch.manual_seed(random_state)
    # ---------------- SHAP STABILITY ---------------------
    if shap_explainer is not None and X_sample is not None:
        try:
            if model_name in DL_MODELS:
                X_sample_t = torch.tensor(X_sample, dtype=torch.float32) if isinstance(X_sample, np.ndarray) else X_sample
                X_noisy_t = X_sample_t + noise * torch.randn_like(X_sample_t)
                shap1 = shap_explainer.shap_values(X_sample_t)
                shap2 = shap_explainer.shap_values(X_noisy_t)
            else:
                X_noisy = X_sample + np.random.normal(0, noise, X_sample.shape)
                shap1 = shap_explainer.shap_values(X_sample)
                shap2 = shap_explainer.shap_values(X_noisy)
            if isinstance(shap1, list):
                shap1 = shap1[0]
                shap2 = shap2[0]
            shap1 = np.array(shap1)
            shap2 = np.array(shap2)
            n = min(shap1.shape[0], shap2.shape[0])
            shap1 = shap1[:n]
            shap2 = shap2[:n]
            shap_stability = np.mean(np.abs(shap1 - shap2))
        except Exception as e: print(f"SHAP stability failed: {e}")
    # ---------------- LIME STABILITY ---------------------
    if lime_explainer is not None and X_sample is not None:
        try:
            predict_fn = get_predict_fn(model, model_name)
            n_samples = min(lime_samples, len(X_sample)) 
            diffs = []
            for i in range(n_samples):
                x_orig = X_sample[i]
                x_noisy = x_orig + np.random.normal(0, noise, x_orig.shape)
                exp1 = lime_explainer.explain_instance(x_orig, predict_fn,
                    num_features=N_TOP_FEATURES_SHOW)
                exp2 = lime_explainer.explain_instance(x_noisy, predict_fn,
                    num_features=N_TOP_FEATURES_SHOW)
                dict1 = dict(exp1.as_list())
                dict2 = dict(exp2.as_list())
                all_keys = set(dict1.keys()).union(dict2.keys())
                vec1 = np.array([dict1.get(k, 0.0) for k in all_keys])
                vec2 = np.array([dict2.get(k, 0.0) for k in all_keys])
                diffs.append(np.mean(np.abs(vec1 - vec2)))
            lime_stability = np.mean(diffs) if len(diffs) > 0 else 0.0
        except Exception as e:  print(f"LIME stability failed: {e}") 
    return shap_stability, lime_stability


def explanation_comprehensiveness(model, model_name, shap_explainer, lime_explainer=None,
                      X_sample=None, feature_names=None, top_k=N_TOP_FEATURES_SHOW):    
    shap_comprehensiveness = 0.0
    lime_comprehensiveness = 0.0
    # ---------------- SHAP COMPREHENSIVENESS ---------------------
    if shap_explainer is not None and X_sample is not None:
        try:
            predict_fn = get_predict_fn(model, model_name)
            if model_name in DL_MODELS:
                X_input = torch.tensor(X_sample, dtype=torch.float32) if isinstance(X_sample, np.ndarray) else X_sample
                shap_values = shap_explainer.shap_values(X_input)
                X_np = X_input.detach().cpu().numpy()
            else:
                X_np = np.array(X_sample)
                shap_values = shap_explainer.shap_values(X_np)    
            if isinstance(shap_values, list): shap_values = shap_values[0]    
            shap_values = np.array(shap_values)    
            mean_importance = np.abs(shap_values).mean(axis=0)
            top_features = np.argsort(mean_importance)[-top_k:]    
            X_ablated = X_np.copy()
            X_ablated[:, top_features] = 0
            original_preds = predict_fn(X_np)
            ablated_preds = predict_fn(X_ablated)
            shap_comprehensiveness = np.mean(original_preds - ablated_preds)    
        except Exception as e: print(f"SHAP comprehensiveness failed: {e}")
    # ---------------- LIME COMPREHENSIVENESS ---------------------
    if lime_explainer is not None and X_sample is not None and feature_names is not None:
        try:
            predict_fn = get_predict_fn(model, model_name)
            n_samples = min(len(X_sample), top_k)
            diffs = []
            for i in range(n_samples):
                x_orig = X_sample[i]
                lime_exp = lime_explainer.explain_instance(x_orig, predict_fn,num_features=top_k)
                lime_feature_names = [f[0] for f in lime_exp.as_list()]
                lime_top_features = []
                for lf in lime_feature_names:
                    feature_name = lf.split()[0]
                    if feature_name in feature_names:
                        lime_top_features.append(feature_names.index(feature_name))
                x_ablated = X_sample.copy()
                if len(lime_top_features) > 0: x_ablated[i, lime_top_features] = 0
                original_pred = predict_fn(x_orig.reshape(1, -1))
                ablated_pred = predict_fn(x_ablated[i].reshape(1, -1))
                diffs.append(np.mean(original_pred - ablated_pred))
            lime_comprehensiveness = np.mean(diffs) if len(diffs) > 0 else 0.0
        except Exception as e: print(f"LIME comprehensiveness failed: {e}")
    return shap_comprehensiveness, lime_comprehensiveness


def explanation_sufficiency(model, model_name, shap_explainer, lime_explainer=None,
                X_sample=None, feature_names=None, top_k=5):
    shap_sufficiency = 0.0
    lime_sufficiency = 0.0
    # ---------------- SHAP SUFFICIENCY ---------------------
    if shap_explainer is not None and X_sample is not None:
        try:
            predict_fn = get_predict_fn(model, model_name)
            if model_name in DL_MODELS:
                X_input = torch.tensor(X_sample, dtype=torch.float32) if isinstance(X_sample, np.ndarray) else X_sample
                shap_values = shap_explainer.shap_values(X_input)
                X_np = X_input.detach().cpu().numpy()
            else:
                X_np = np.array(X_sample)
                shap_values = shap_explainer.shap_values(X_np)
            if isinstance(shap_values, list): shap_values = shap_values[0]    
            shap_values = np.array(shap_values)    
            mean_importance = np.abs(shap_values).mean(axis=0)
            top_features = np.argsort(mean_importance)[-top_k:]    
            X_subset = np.zeros_like(X_np)
            X_subset[:, top_features] = X_np[:, top_features]    
            original_preds = predict_fn(X_np)
            subset_preds = predict_fn(X_subset)    
            shap_sufficiency = np.mean(np.abs(original_preds - subset_preds))    
        except Exception as e: print(f"SHAP sufficiency failed: {e}")
    # ---------------- LIME SUFFICIENCY ---------------------
    if lime_explainer is not None and X_sample is not None and feature_names is not None:
        try:
            predict_fn = get_predict_fn(model, model_name)
            n_samples = min(len(X_sample), top_k)
            diffs = []
            for i in range(n_samples):
                x_orig = X_sample[i]
                lime_exp = lime_explainer.explain_instance(x_orig,predict_fn,num_features=top_k)
                lime_feature_names = [f[0] for f in lime_exp.as_list()]
                lime_top_features = []
                for lf in lime_feature_names:
                    feature_name = lf.split()[0]
                    if feature_name in feature_names:
                        lime_top_features.append(feature_names.index(feature_name))
                x_subset = np.zeros_like(x_orig)
                if len(lime_top_features) > 0:
                    x_subset[lime_top_features] = x_orig[lime_top_features]
                original_pred = predict_fn(x_orig.reshape(1, -1))
                subset_pred = predict_fn(x_subset.reshape(1, -1))
                diffs.append(np.mean(np.abs(original_pred - subset_pred)))
            lime_sufficiency = np.mean(diffs) if len(diffs) > 0 else 0.0

        except Exception as e: print(f"LIME sufficiency failed: {e}")
    return shap_sufficiency, lime_sufficiency


def explanation_infidelity(model, model_name, shap_explainer=None, lime_explainer=None,
                          X_sample=None, feature_names=None, noise=0.01, lime_samples=LIME_SAMPLE_SIZE):
    shap_infidelity = 0.0
    lime_infidelity = 0.0
    # ---------------- SHAP INFIDELITY ---------------------
    if shap_explainer is not None and X_sample is not None:
        try:
            predict_fn = get_predict_fn(model, model_name)
            if model_name in DL_MODELS:
                X_tensor = torch.tensor(X_sample, dtype=torch.float32) if isinstance(X_sample, np.ndarray) else X_sample
                noise_tensor = noise * torch.randn_like(X_tensor)
                X_perturbed = X_tensor - noise_tensor
                preds = predict_fn(X_tensor)
                preds_perturbed = predict_fn(X_perturbed)    
                shap_vals = shap_explainer.shap_values(X_tensor)    
                noise_vec = noise_tensor.detach().cpu().numpy()
                pred_diff = (preds - preds_perturbed)    
            else:
                X_np = np.array(X_sample)
                noise_vec = np.random.normal(0, noise, X_np.shape)
                X_perturbed = X_np - noise_vec    
                preds = predict_fn(X_np)
                preds_perturbed = predict_fn(X_perturbed)
                pred_diff = preds - preds_perturbed    
                shap_vals = shap_explainer.shap_values(X_np)    
            # Normalize SHAP shape
            if isinstance(shap_vals, list): shap_vals = np.stack(shap_vals, axis=2)
            elif len(shap_vals.shape) == 2: shap_vals = shap_vals[:, :, np.newaxis]    
            shap_vals = np.array(shap_vals)    
            n = min(pred_diff.shape[0], shap_vals.shape[0])
            pred_diff = pred_diff[:n]
            shap_vals = shap_vals[:n]
            noise_vec = noise_vec[:n]    
            noise_expanded = noise_vec[:, :, np.newaxis]
            approx = np.sum(shap_vals * noise_expanded, axis=1)    
            shap_infidelity = float(np.mean((pred_diff - approx) ** 2))    
        except Exception as e: print(f"SHAP infidelity failed: {e}")
    # ---------------- LIME INFIDELITY ---------------------
    if lime_explainer is not None and X_sample is not None:
        try:
            predict_fn = get_predict_fn(model, model_name)
            n_samples = min(lime_samples, len(X_sample))
            errors = []
            for i in range(n_samples):
                x_orig = X_sample[i]
                noise_vec = np.random.normal(0, noise, x_orig.shape)
                x_perturbed = x_orig - noise_vec
                pred = predict_fn(x_orig.reshape(1, -1))
                pred_perturbed = predict_fn(x_perturbed.reshape(1, -1))
                pred_diff = pred - pred_perturbed
                lime_exp = lime_explainer.explain_instance(x_orig,predict_fn, 
                                                           num_features=len(x_orig))
                lime_dict = dict(lime_exp.as_list())
                approx = 0.0
                for j, fname in enumerate(feature_names):
                    weight = 0.0
                    for key in lime_dict:
                        if key.split()[0] == fname:
                            weight = lime_dict[key]
                            break
                    approx += weight * noise_vec[j]
                errors.append((pred_diff - approx) ** 2)
            lime_infidelity = float(np.mean(errors)) if len(errors) > 0 else 0.0
        except Exception as e: print(f"LIME infidelity failed: {e}")
    return shap_infidelity, lime_infidelity


def feature_agreement(shap_values, lime_exp, feature_names, top_k=N_TOP_FEATURES_SHOW):
    try:
        if isinstance(shap_values, list): shap_values_array = np.stack(shap_values, axis=2)
        elif len(shap_values.shape) == 3: shap_values_array = shap_values
        else: shap_values_array = shap_values[:, :, np.newaxis]
        mean_abs_importance = np.abs(shap_values_array).mean(axis=(0, 2))
        top_feature_indices = np.argsort(mean_abs_importance)[-top_k:]
        shap_top_features = top_feature_indices.astype(int).tolist()
        
        lime_feature_names = [f[0] for f in lime_exp.as_list()]
        lime_top_indices = []
        for feature in lime_feature_names:
            feature_name = feature.split()[0]
            if feature_name in feature_names:
                lime_top_indices.append(feature_names.index(feature_name))
        intersection_count = len(set(shap_top_features).intersection(set(lime_top_indices)))
        return intersection_count / top_k
    except Exception as e:
        print("Feature Agreement failed:", e)
        return 0.0   


def rank_correlation(shap_values, lime_exp, feature_names):
    try:
        if isinstance(shap_values, list): shap_arr = np.stack(shap_values, axis=2)
        elif len(shap_values.shape) == 3: shap_arr = shap_values
        else: shap_arr = shap_values[:, :, np.newaxis]
        shap_importance = np.abs(shap_arr).mean(axis=(0, 2))
        lime_dict = dict(lime_exp.as_list())
        lime_importance = np.zeros(len(feature_names))
        for i, fname in enumerate(feature_names):
            for key in lime_dict:
                if fname in key:
                    lime_importance[i] = abs(lime_dict[key])
        shap_importance = np.ravel(shap_importance)
        lime_importance = np.ravel(lime_importance)
        corr, _ = spearmanr(shap_importance, lime_importance)
        if np.isnan(corr): corr = 0.0
        return float(corr)
    except Exception as e:
        print("Rank Correlation failed:", e)
        return 0.0


# =========================================================
# [XAI] Revised explanation-quality protocol (R1)
# =========================================================
# Both methods explain the SAME XAI_N_INSTANCES test flows and the SAME target:
# the predicted probability f_c(x) of the class c predicted for x.
#   * SHAP : TreeExplainer(model_output="probability", interventional) for tree
#            ensembles, otherwise a model-agnostic Permutation explainer on the
#            softmax/predict_proba output (DL and meta-learners alike).
#   * LIME : LimeTabularExplainer on continuous (non-discretised) standardised
#            inputs, all d features, XAI_LIME_SAMPLES neighbourhood samples.
# Metrics (per instance, then averaged; failures are NaN, never 0):
#   fidelity           (f_c(x) - surrogate(x))^2   SHAP: base+sum(phi); LIME: local_pred
#   infidelity         E_I[(I.phi - (f_c(x) - f_c(x-I)))^2], I ~ N(0, sigma^2)
#   stability          0.5*||phi_n(x) - phi_n(x')||_1, phi_n = phi/||phi||_1, x' = x+N(0,sigma^2)
#   sparsity (higher = sparser) share of |phi|/max|phi| < eps
#   comprehensiveness  f_c(x) - f_c(x with top-k features set to the training mean 0)
#   sufficiency        f_c(x) - f_c(x with all but the top-k features set to 0)
#   feature agreement  |topK_shap & topK_lime| / K       (per instance)
#   rank correlation   Spearman(|phi_shap|, |w_lime|)     (per instance)

def _shap_explainer(model, name, predict_fn, background):
    """Return a callable X -> (phi[n,d,C], base[n,C])."""
    # CatBoost is excluded: TreeExplainer(model_output="probability") crashes in
    # native code for CatBoost (shap 0.54 / catboost 1.2); it uses Permutation.
    if name in TREES_MODELS and name != "CatBoost":
        try:
            expl = shap.TreeExplainer(model, data=background, model_output="probability",
                                      feature_perturbation="interventional")
            def run(X):
                v = expl.shap_values(X, check_additivity=False)
                if isinstance(v, list): v = np.stack(v, axis=-1)
                v = np.asarray(v)
                if v.ndim == 2:          # binary model with a single output
                    v = np.stack([-v, v], axis=-1)
                ev = np.atleast_1d(np.asarray(expl.expected_value, dtype=float))
                if ev.size == 1: ev = np.array([1 - ev[0], ev[0]])
                return v, np.tile(ev, (len(X), 1))
            run(background[:2])          # probe once; fall back on failure
            return run, "TreeExplainer(probability)"
        except Exception as e:
            print(f"  TreeExplainer(probability) unavailable for {name} ({e}); "
                  "using the Permutation explainer")
    masker = shap.maskers.Independent(background, max_samples=len(background))
    expl = shap.explainers.Permutation(predict_fn, masker)
    d = background.shape[1]
    def run(X):
        ex = expl(X, max_evals=max(2 * d + 1, 10 * d), silent=True)
        return np.asarray(ex.values), np.asarray(ex.base_values)
    return run, "Permutation"


def _lime_vector(explainer, x, predict_fn, c, d, seed):
    explainer.random_state = np.random.RandomState(seed)   # same draw per call
    exp = explainer.explain_instance(x, predict_fn, labels=(int(c),), num_features=d,
                                     num_samples=XAI_LIME_SAMPLES)
    w = np.zeros(d)
    for j, wj in exp.as_map()[int(c)]: w[j] = wj
    # plotting helpers call exp.as_list() without a label: bind the explained class
    _al = exp.as_list
    exp.as_list = lambda label=int(c), **kw: _al(label=label, **kw)
    _apf = exp.as_pyplot_figure
    exp.as_pyplot_figure = lambda label=int(c), **kw: _apf(label=label, **kw)
    local_pred = float(np.ravel(exp.local_pred)[0]) if exp.local_pred is not None else np.nan
    return w, local_pred, float(exp.score), exp


def _l1n(v):
    s = np.sum(np.abs(v)); return v / s if s > 0 else v


def evaluate_explanations(model, name, X_train_sc, X_eval, feature_names, class_names,
                          dataset_name, model_label):
    """Compute SHAP and LIME on the same instances and score them.
    Returns (metrics dict, shap matrix [n,d] for plots, one LIME Explanation, LIME explainer)."""
    rs = np.random.default_rng(SEED)
    predict_fn = get_predict_fn(model, name)
    n, d = X_eval.shape
    bg_idx = rs.choice(len(X_train_sc), size=min(XAI_BACKGROUND, len(X_train_sc)), replace=False)
    background = X_train_sc[bg_idx]
    lime_bg = X_train_sc[rs.choice(len(X_train_sc), size=min(5000, len(X_train_sc)), replace=False)]
    lime_explainer = LimeTabularExplainer(lime_bg, feature_names=feature_names,
        class_names=class_names, mode="classification", discretize_continuous=False,
        sample_around_instance=True, random_state=SEED)
    lime_scale = getattr(lime_explainer.scaler, "scale_", np.ones(d))

    P = predict_fn(X_eval); cls = P.argmax(1); f = P[np.arange(n), cls]
    X_noisy = X_eval + rs.normal(0, XAI_NOISE, X_eval.shape)
    f_c = lambda Xb, c: predict_fn(Xb)[:, c]

    rec = {k: np.full(n, np.nan) for k in [
        "shap_fidelity", "lime_fidelity", "shap_infidelity", "lime_infidelity",
        "shap_stability", "lime_stability", "shap_sparsity", "lime_sparsity",
        "shap_comprehensiveness", "lime_comprehensiveness", "shap_sufficiency",
        "lime_sufficiency", "feature_agreement", "rank_correlation", "lime_r2"]}
    PHI = np.full((n, d), np.nan); W = np.full((n, d), np.nan)

    # ---- SHAP ----
    shap_ok = False
    try:
        run, kind = _shap_explainer(model, name, predict_fn, background)
        v, b = run(X_eval); v2, _ = run(X_noisy)
        PHI = v[np.arange(n), :, cls]; PHI2 = v2[np.arange(n), :, cls]
        base = b[np.arange(n), cls]
        rec["shap_fidelity"] = (f - (base + PHI.sum(1))) ** 2
        rec["shap_stability"] = 0.5 * np.abs(np.apply_along_axis(_l1n, 1, PHI)
                                             - np.apply_along_axis(_l1n, 1, PHI2)).sum(1)
        shap_ok = True
        print(f"  SHAP via {kind}")
    except Exception as e:
        print(f"  SHAP failed for {model_label}: {e}  -> SHAP metrics set to NaN")

    # ---- LIME ----
    lime_ok, lime_exp_plot = False, None
    try:
        for i in range(n):
            w, lp, r2, exp = _lime_vector(lime_explainer, X_eval[i], predict_fn, cls[i], d, SEED + i)
            w2, _, _, _ = _lime_vector(lime_explainer, X_noisy[i], predict_fn, cls[i], d, SEED + i)
            W[i] = w; rec["lime_fidelity"][i] = (f[i] - lp) ** 2; rec["lime_r2"][i] = r2
            rec["lime_stability"][i] = 0.5 * np.abs(_l1n(w) - _l1n(w2)).sum()
            if i == min(LIME_SAMPLE_SIZE, n - 1): lime_exp_plot = exp
        lime_ok = True
    except Exception as e:
        print(f"  LIME failed for {model_label}: {e}  -> LIME metrics set to NaN")

    # ---- shared metrics ----
    for i in range(n):
        x, c = X_eval[i], cls[i]
        I = rs.normal(0, XAI_NOISE, (XAI_N_PERTURB, d))
        delta = f[i] - f_c(x[None, :] - I, c)
        for tag, phi, ok in (("shap", PHI[i], shap_ok), ("lime", W[i] / lime_scale, lime_ok)):
            if not ok: continue
            rec[f"{tag}_infidelity"][i] = np.mean((I @ phi - delta) ** 2)
            a = np.abs(phi); m = a.max()
            rec[f"{tag}_sparsity"][i] = np.mean(a / m < XAI_SPARSITY_EPS) if m > 0 else np.nan
            top = np.argsort(-a)[:XAI_TOP_K]
            x_del = x.copy(); x_del[top] = 0.0
            x_keep = np.zeros_like(x); x_keep[top] = x[top]
            pr = f_c(np.stack([x_del, x_keep]), c)
            rec[f"{tag}_comprehensiveness"][i] = f[i] - pr[0]
            rec[f"{tag}_sufficiency"][i] = f[i] - pr[1]
        if shap_ok and lime_ok:
            wl = W[i] / lime_scale
            K = min(XAI_AGREE_K, max(1, d // 3))   # avoid a trivial overlap when d is small
            ts = set(np.argsort(-np.abs(PHI[i]))[:K])
            tl = set(np.argsort(-np.abs(wl))[:K])
            rec["feature_agreement"][i] = len(ts & tl) / K
            rho = spearmanr(np.abs(PHI[i]), np.abs(wl)).correlation
            rec["rank_correlation"][i] = rho if np.isfinite(rho) else np.nan

    # per-instance records -> CSV (used for instance-level paired tests)
    inst = pd.DataFrame(rec); inst.insert(0, "pred_class", cls); inst.insert(0, "test_index", np.arange(n))
    inst.to_csv(os.path.join(OUT_DIR, f"{dataset_name}_{model_label}_XAI_instances.csv"), index=False)
    metrics = {k: float(np.nanmean(v)) if np.isfinite(v).any() else np.nan for k, v in rec.items()}
    metrics["xai_n_instances"] = n
    return metrics, (PHI if shap_ok else None), lime_exp_plot, lime_explainer



# =========================================================
# Unified pipeline
# =========================================================    

def run_pipeline(dataset_name, model, name, X_train_sc, X_train_t, y_train, train_loader,
                 X_test, X_test_sc, y_test_np, le, feature_names,  k_shot=None, 
                 is_torch=False, is_meta=False, val_loader=None, X_meta=None, y_meta=None):
    """Train, evaluate and explain a single model.

    Parameters
    ----------
    X_test : pd.DataFrame  (unscaled test features, used for SHAP/LIME plots)
    X_test_sc : np.ndarray (scaled test features, used for prediction)
    y_test_np : np.ndarray (int64 labels)
    """
    m_results = {}
    new_name = f"{name} ({k_shot}-shot)" if k_shot else name

    # -------- Training --------
    start_train = time.time()
    if is_meta:
        # [META] episodes and the 50-shot support come from real (pre-SMOTE) flows
        Xm = X_meta if X_meta is not None else X_train_sc
        ym = y_meta if y_meta is not None else y_train
        model = train_meta(dataset_name, model, Xm, ym, k_shot)
    elif is_torch: model = train_torch(dataset_name, model, train_loader, val_loader=val_loader)
    else: 
        if isinstance(model, LGBMClassifier):
            pbar = tqdm(total=model.n_estimators, desc=f"{dataset_name}: Training {model.__class__.__name__}")
            def tqdm_callback(env): pbar.update(1)
            model.fit(X_train_sc,y_train,callbacks=[tqdm_callback],)
        else:
            with tqdm(total=1, desc=f"{dataset_name}: Training {model.__class__.__name__}") as pbar:
                model.fit(X_train_sc, y_train)
                pbar.update(1)
    training_time = time.time() - start_train

    # -------- Evaluation --------
    start_test = time.time()
    y_pred, y_prob, test_metrics = evaluate_model(
        model=model, model_name=name, X=X_test_sc,
        y_true=y_test_np, is_torch=is_torch
    )
    testing_time = time.time() - start_test

    print(f"\n\n\n\n\nModel: {new_name} - ({dataset_name})\n",
          classification_report(y_test_np, y_pred, target_names=le.classes_, zero_division=0))

    # -------- Predict function --------
    predict_fn = get_predict_fn(model, name)
    class_names = le.classes_.tolist()
    n_xai = min(XAI_N_INSTANCES, len(X_test_sc))
    X_sample = X_test_sc[:n_xai]
    lime_idx = min(LIME_SAMPLE_SIZE, n_xai - 1)
    xai = {k: np.nan for k in ["feature_agreement", "rank_correlation", "shap_fidelity",
        "lime_fidelity", "shap_infidelity", "lime_infidelity", "shap_sparsity",
        "lime_sparsity", "shap_stability", "lime_stability", "shap_comprehensiveness",
        "lime_comprehensiveness", "shap_sufficiency", "lime_sufficiency", "lime_r2",
        "xai_n_instances"]}
    shap_values, lime_exp, lime_explainer = None, None, None

    # -------- Explainability ([XAI] revised protocol) --------
    if EXPLAINABILITY:
        print(f"{new_name} : Computing SHAP, LIME and XAI metrics (n={n_xai})...")
        label = re.sub(r"[^A-Za-z0-9_\-]+", "_", new_name)
        try:
            xai, shap_values, lime_exp, lime_explainer = evaluate_explanations(
                model, name, X_train_sc, X_sample, feature_names, class_names,
                dataset_name, label)
        except Exception as e:
            print(f"XAI evaluation failed for {new_name}: {e}")

    # -------- Save results --------  
    m_results[new_name] = {
        'seed': SEED,
        'accuracy': test_metrics['acc'],
        'AUC': test_metrics['auc'],
        'precision': test_metrics['precision'],
        'recall': test_metrics['recall'],
        'f1_score': test_metrics['f1_score'],
        'cohen_kappa': test_metrics['cohen_kappa'],
        **xai,
        'train_time_sec': training_time,
        'test_time_sec': testing_time
    }
    print("\n")
    for k, v in m_results[new_name].items(): print(f"\t {k:22}: {float(v)}")
    print("\n")

    # -------- Plots --------
    plot_confusion_matrix(dataset_name, y_test_np, y_pred, le.classes_, model_name=new_name)
    plot_multiclass_roc(dataset_name, y_test_np, y_prob, le.classes_, model_name=new_name)
    plot_feature_importance(dataset_name, model, new_name, feature_names, X_sample, predict_fn=predict_fn)
    if EXPLAINABILITY and shap_values is not None and lime_exp is not None:
        X_test = X_test.iloc[:len(shap_values)]
        plot_feature_importance_xai(dataset_name, new_name, X_test, shap_values, lime_exp, class_names=class_names)
        plot_beeswarm_xai(dataset_name, new_name, X_test, shap_values, lime_explainer, X_test_sc,
                          predict_fn=predict_fn, n_samples=min(30, len(X_test)))
        plot_waterfall_xai(dataset_name, new_name, X_test, y_test_np, le, WATERFALL_INSTANCE_IDX, shap_values,
                       lime_exp, X_test_sc, predict_fn=predict_fn)
        plot_decision_xai(dataset_name, new_name, model, X_test, X_test_sc, shap_values, lime_exp,
                      sample_idx=lime_idx, class_names=class_names)
        plot_explanation_xai(dataset_name, shap_values, X_test, lime_exp, new_name, sample_idx=lime_idx)
    return m_results
    
    

# =========================================================
# Model factories (shared by the main run, LOAFO and HPO)
# =========================================================
class ResNetH(nn.Module):
    """ResNet with tunable width / depth / dropout (HPO)."""
    def __init__(self, input_dim, num_classes, width=128, n_blocks=3, dropout=0.2):
        super().__init__()
        self.fc_in = nn.Linear(input_dim, width)
        blocks = []
        for _ in range(n_blocks):
            b = ResBlock(width); b.net[3] = nn.Dropout(dropout); blocks.append(b)
        self.blocks = nn.Sequential(*blocks)
        self.fc_out = nn.Linear(width, num_classes)
    def forward(self, x):
        return self.fc_out(self.blocks(F.relu(self.fc_in(x))))


class DenseNetH(nn.Module):
    """DenseNet with tunable growth rate / number of blocks (HPO)."""
    def __init__(self, input_dim, num_classes, growth=64, n_blocks=3):
        super().__init__()
        self.fc_in = nn.Linear(input_dim, growth)
        self.blocks = nn.ModuleList([DenseBlock(growth * (i + 1), growth) for i in range(n_blocks)])
        self.fc_out = nn.Linear(growth * (n_blocks + 1), num_classes)
    def forward(self, x):
        x = F.relu(self.fc_in(x))
        for b in self.blocks: x = b(x)
        return self.fc_out(x)


def make_ml(name, **kw):
    base = {
        'DT': lambda: DecisionTreeClassifier(max_depth=6, random_state=SEED, class_weight='balanced'),
        'RF': lambda: RandomForestClassifier(n_estimators=200, max_depth=10, random_state=SEED, class_weight='balanced', n_jobs=-1),
        'XGBoost': lambda: XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=SEED, tree_method='hist'),
        'LightGBM': lambda: LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=SEED, class_weight='balanced', min_child_samples=20, force_row_wise=True, verbose=-1),
        'CatBoost': lambda: CatBoostClassifier(iterations=300, depth=6, random_seed=SEED, verbose=0),
    }[name]()
    if kw: base.set_params(**kw)
    return base


def make_dl(name, n_feats, num_classes, **kw):
    if name == "ResNet" and kw: return ResNetH(n_feats, num_classes, **kw)
    if name == "DenseNet" and kw: return DenseNetH(n_feats, num_classes, **kw)
    return {"LSTM": LSTM, "CNN": CNN, "ResNet": ResNet, "DenseNet": DenseNet,
            "Transformer": Transformer}[name](n_feats, num_classes)


def make_meta(name, n_feats, num_classes, hidden=META_HIDDEN):
    if name == "ProtoNet": return ProtoNet(n_feats, num_classes, hidden=hidden, emb_dim=hidden)
    return GradientMetaLearner(n_feats, num_classes, algo=name, hidden=hidden)


def family_of(name):
    if name in ("DT", "RF", "XGBoost", "LightGBM", "CatBoost"): return "ML"
    if name in ("LSTM", "CNN", "ResNet", "DenseNet", "Transformer"): return "DL"
    return "Meta"


def _fit_supervised(name, X, y, X_va, y_va, n_classes, dl_kw=None, ml_kw=None, lr=0.001, batch=256):
    """Train an ML or DL model on (X, y); DL uses (X_va, y_va) for early stopping."""
    if family_of(name) == "ML":
        m = make_ml(name, **(ml_kw or {})); m.fit(X, y); return m
    torch.manual_seed(SEED)
    m = make_dl(name, X.shape[1], n_classes, **(dl_kw or {}))
    g = torch.Generator(); g.manual_seed(SEED)
    tl = DataLoader(TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)),
                    batch_size=batch, shuffle=True, generator=g)
    vl = DataLoader(TensorDataset(torch.tensor(X_va, dtype=torch.float32), torch.tensor(y_va, dtype=torch.long)),
                    batch_size=batch, shuffle=False)
    return train_torch("hpo", m, tl, val_loader=vl, lr=lr)


def _predict(model, X):
    return get_predict_fn(model)(X).argmax(1)


# =========================================================
# [LOAFO] Leave-one-attack-family-out (class-disjoint) protocol
# =========================================================
def run_loafo(dataset_name, le, feature_names, X_tr, y_tr, X_va, y_va, X_te, y_te):
    """For each of the LOAFO_N_FAMILIES largest attack families F:
    remove F from training (and from the validation set used for early
    stopping); then give K' labelled flows of F (from the training split,
    disjoint from the test split) to every model:
      ML/DL  : re-fitted from scratch on base + K' flows (SMOTE to T as usual)
      Meta   : meta-trained on base classes only; adapted on a support set of
               ADAPT_SHOTS flows per base class + the K' flows of F
    and measure recall on F, the benign false-positive rate and macro-F1."""
    global SAVE_PLOTS
    SAVE_PLOTS = False
    C = len(le.classes_)
    benign = int(np.where(le.classes_ == "benign")[0][0]) if "benign" in le.classes_ else None
    counts = pd.Series(y_tr).value_counts()
    fams = [int(c) for c in counts.index if c != benign][:LOAFO_N_FAMILIES]
    rows = []
    for Fc in fams:
        base = y_tr != Fc
        pool = np.where(y_tr == Fc)[0]
        va_keep = y_va != Fc
        for kp in LOAFO_SHOTS:
            rng = np.random.default_rng(SEED + kp)
            pick = rng.choice(pool, size=min(kp, len(pool)), replace=False)
            X_sup = np.concatenate([X_tr[base], X_tr[pick]]); y_sup = np.concatenate([y_tr[base], y_tr[pick]])
            for name in LOAFO_MODELS:
                t0 = time.time()
                set_all_seeds(SEED)
                try:
                    if family_of(name) == "Meta":
                        m = make_meta(name, X_tr.shape[1], C)
                        Xb, yb = X_tr[base], y_tr[base]
                        sidx = np.concatenate([rng.choice(np.where(yb == c)[0],
                                    size=min(int(np.sum(yb == c)), ADAPT_SHOTS), replace=False)
                                    for c in np.unique(yb)])
                        sX = np.concatenate([Xb[sidx], X_tr[pick]])
                        sy = np.concatenate([yb[sidx], y_tr[pick]])
                        m = train_meta(dataset_name, m, Xb, yb, k_shot=20, support=(sX, sy))
                    else:
                        Xs, ys = apply_smote_if_needed(le, X_sup, y_sup)
                        m = _fit_supervised(name, Xs, ys, X_va[va_keep], y_va[va_keep], C)
                    yp = _predict(m, X_te)
                    recF = recall_score(y_te == Fc, yp == Fc, zero_division=0)
                    fpr = float(np.mean(yp[y_te == benign] != benign)) if benign is not None else np.nan
                    rows.append(dict(seed=SEED, dataset=dataset_name, held_out=le.classes_[Fc],
                                     k_prime=len(pick), model=name, family=family_of(name),
                                     recall_F=recF, benign_FPR=fpr,
                                     macro_f1=f1_score(y_te, yp, average='macro', zero_division=0),
                                     time_sec=time.time() - t0))
                    print(f"  [LOAFO] {dataset_name} F={le.classes_[Fc]} K'={len(pick)} {name}: "
                          f"recall_F={recF:.3f} FPR={fpr:.4f}")
                except Exception as e:
                    print(f"  [LOAFO] {name} failed for F={le.classes_[Fc]}: {e}")
            pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, f"{dataset_name}_LOAFO.csv"), index=False)
    SAVE_PLOTS = True
    return pd.DataFrame(rows)


# =========================================================
# [HPO] Budget-matched hyper-parameter optimisation
# =========================================================
def run_hpo(dataset_name, le, X_tr, y_tr, X_tr_real, y_tr_real, X_va, y_va, X_te, y_te,
            feature_names):
    """Optuna TPE, HPO_TRIALS trials and the same wall-clock cap per model,
    objective = validation macro-F1; best configuration refitted and scored on
    the test split next to the default configuration."""
    import optuna
    global SAVE_PLOTS
    SAVE_PLOTS = False
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    C = len(le.classes_); rows = []
    def score(m, X, y): return f1_score(y, _predict(m, X), average='macro', zero_division=0)

    def build(name, p):
        global META_LR, INNER_LR
        fam = family_of(name)
        if fam == "ML":
            return _fit_supervised(name, X_tr, y_tr, X_va, y_va, C, ml_kw=p)
        if fam == "DL":
            dl = {k: v for k, v in p.items() if k not in ("lr", "batch")}
            return _fit_supervised(name, X_tr, y_tr, X_va, y_va, C, dl_kw=dl,
                                   lr=p.get("lr", 1e-3), batch=p.get("batch", 256))
        old = (META_LR, INNER_LR)
        META_LR, INNER_LR = p.get("meta_lr", META_LR), p.get("inner_lr", INNER_LR)
        try:
            m = make_meta(name, X_tr.shape[1], C, hidden=p.get("hidden", META_HIDDEN))
            return train_meta(dataset_name, m, X_tr_real, y_tr_real, k_shot=20)
        finally:
            META_LR, INNER_LR = old

    def space(name, t):
        if name == "XGBoost":
            return dict(n_estimators=t.suggest_int("n_estimators", 100, 800),
                        max_depth=t.suggest_int("max_depth", 3, 12),
                        learning_rate=t.suggest_float("learning_rate", 1e-3, 0.3, log=True),
                        subsample=t.suggest_float("subsample", 0.5, 1.0),
                        colsample_bytree=t.suggest_float("colsample_bytree", 0.5, 1.0),
                        min_child_weight=t.suggest_float("min_child_weight", 1, 10))
        if name == "CatBoost":
            return dict(iterations=t.suggest_int("iterations", 100, 800),
                        depth=t.suggest_int("depth", 4, 10),
                        learning_rate=t.suggest_float("learning_rate", 1e-3, 0.3, log=True),
                        l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1, 10))
        if name == "ResNet":
            return dict(lr=t.suggest_float("lr", 1e-4, 1e-2, log=True),
                        batch=t.suggest_categorical("batch", [128, 256, 512]),
                        width=t.suggest_categorical("width", [64, 128, 256]),
                        n_blocks=t.suggest_int("n_blocks", 1, 4),
                        dropout=t.suggest_float("dropout", 0.0, 0.5))
        if name == "DenseNet":
            return dict(lr=t.suggest_float("lr", 1e-4, 1e-2, log=True),
                        batch=t.suggest_categorical("batch", [128, 256, 512]),
                        growth=t.suggest_categorical("growth", [32, 64, 128]),
                        n_blocks=t.suggest_int("n_blocks", 1, 4))
        return dict(meta_lr=t.suggest_float("meta_lr", 1e-4, 1e-2, log=True),
                    inner_lr=t.suggest_float("inner_lr", 1e-3, 1e-1, log=True),
                    hidden=t.suggest_categorical("hidden", [32, 64, 128, 256]))

    for name in HPO_MODELS:
        Xv = X_va
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(lambda t: score(build(name, space(name, t)), Xv, y_va),
                       n_trials=HPO_TRIALS, timeout=HPO_TIMEOUT_SEC, catch=(Exception,))
        set_all_seeds(SEED)
        default = build(name, {})
        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        best_p = study.best_params if done else {}     # no completed trial -> default
        tuned = build(name, best_p) if done else default
        rows.append(dict(seed=SEED, dataset=dataset_name, model=name, family=family_of(name),
                         trials=len(done), best_val_f1=study.best_value if done else np.nan,
                         test_f1_default=score(default, X_te, y_te),
                         test_f1_tuned=score(tuned, X_te, y_te),
                         best_params=str(best_p)))
        print(f"  [HPO] {dataset_name} {name}: default {rows[-1]['test_f1_default']:.4f} "
              f"-> tuned {rows[-1]['test_f1_tuned']:.4f} ({len(study.trials)} trials)")
        pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, f"{dataset_name}_HPO.csv"), index=False)
    SAVE_PLOTS = True
    return pd.DataFrame(rows)


# =========================================================
# RUN DATASET
# =========================================================
def run_dataset(dataset_name: str, seed: int = SEED):
    global TREES_MODELS, DL_MODELS, META_MODELS
    set_all_seeds(seed)                         # [SEED]
    rep = (60 - len(dataset_name)) // 2
    print("\n" + "=" * rep + f" {dataset_name} " + "=" * rep)
    out_dir = set_output_dir(dataset_name)
    print(f"Results will be saved to: {out_dir}")
    
    spec = DATASETS[dataset_name]
    rng = np.random.default_rng(SEED)    
    t0 = time.time()
    result = load_dataset(spec, rng)
    dt = time.time() - t0  
    
    if result is None: 
        print(f" [{dataset_name}] failed or skipped")
    else:
        print(f" [{dataset_name}] done in {dt:.0f}s\n")
        X, y, y_labels, le, feature_names = result
        # [REPRO] class mapping and run configuration saved with every run
        pd.DataFrame({"code": range(len(le.classes_)), "class": le.classes_,
                      "count": [int((y == c).sum()) for c in range(len(le.classes_))]}) \
            .to_csv(os.path.join(OUT_DIR, "Class_Mapping.csv"), index=False)
        import json
        cfg = {k: v for k, v in globals().items() if k.isupper()
               and isinstance(v, (int, float, str, bool, list, tuple))}
        cfg.update(dataset=spec.name, label_column=spec.label_column,
                   drop_columns=list(spec.drop_columns), leak_columns=list(spec.leak_columns),
                   kept_features=list(feature_names))
        with open(os.path.join(OUT_DIR, "Run_Config.json"), "w") as fh:
            json.dump(cfg, fh, indent=2, default=str)
        
        # --- Spliting -------------------------
        tr_rat, va_rat, te_rat = SPLIT_COEF
        new_rat = va_rat / (tr_rat + va_rat)
        indices = np.arange(len(X))        
        try:
            tr_va_idx, te_idx = train_test_split(indices, test_size=te_rat, stratify=y, random_state=SEED)
            tr_idx, va_idx = train_test_split(tr_va_idx, test_size=new_rat, stratify=y[tr_va_idx], random_state=SEED)
        except ValueError:
            tr_va_idx, te_idx = train_test_split(indices, test_size=te_rat, random_state=SEED)
            tr_idx, va_idx = train_test_split(tr_va_idx, test_size=new_rat, random_state=SEED)
        
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]
        X_te, y_te = X[te_idx], y[te_idx]

        # --- Feature selection (SelectKBest, fitted on train split) ---
        X_tr, X_va, X_te, X, feature_names, selector = select_features(
            dataset_name, X_tr, X_va, X_te, y_tr, X, feature_names, k=SELECT_K_BEST)

        # --- Scaling --------------------------
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_va_sc = scaler.transform(X_va)
        X_te_sc = scaler.transform(X_te)

        # --- Class balancing (SMOTE on the TRAIN split only) ---------------
        print("\nChecking class balance on the training split...")
        X_tr_real, y_tr_real = X_tr_sc.copy(), np.asarray(y_tr).copy()   # [META]
        X_tr_sc, y_tr = apply_smote_if_needed(le, X_tr_sc, y_tr,
            min_rows_per_class=spec.min_rows_per_class)

        y_va_np = (y_va.to_numpy() if isinstance(y_va, pd.Series) else y_va).astype(np.int64)
        y_te_np = (y_te.to_numpy() if isinstance(y_te, pd.Series) else y_te).astype(np.int64)

        # Unscaled test set as DataFrame (needed by SHAP/LIME plotting functions)
        X_te_df = pd.DataFrame(X_te, columns=feature_names)

        # --- For torch -------------------------
        y_tr_t = torch.tensor(np.asarray(y_tr), dtype=torch.long)
        X_tr_t = torch.tensor(X_tr_sc, dtype=torch.float32)
        X_va_t = torch.tensor(X_va_sc, dtype=torch.float32)
        y_va_t = torch.tensor(y_va_np, dtype=torch.long)
        
        g = torch.Generator(); g.manual_seed(SEED)                  # [SEED]
        train_loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=256, shuffle=True,
                                  generator=g)
        val_loader = DataLoader(TensorDataset(X_va_t, y_va_t), batch_size=256, shuffle=False)
        num_classes = len(np.unique(y_tr))
        
        # --- Isolation forest -------------------
        iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=SEED, n_jobs=-1)
        iso.fit(X_tr_sc)
        anomaly_scores = iso.decision_function(X_te_sc)
        
        # --- General plots -------------------
        plot_data_distribution(dataset_name, X, y,  tr_idx, va_idx, te_idx, le, isML=False)
        plot_dataset_heatmap(dataset_name, X, y, y_labels, feature_names, max_features=N_TOP_FEATURES_SHOW)
        plot_anomaly_distribution(dataset_name, anomaly_scores)
        
        if EXPLAINABILITY: 
            plot_pca_projection(dataset_name, X_te_sc, y_te, le)
            plot_tsne_projection(dataset_name, X_te_sc, y_te, le)
        
        # --- Models -------------------
        print("\nTraining Models...")

        ml_models = {
            'DT': DecisionTreeClassifier(max_depth=6, random_state=SEED, class_weight='balanced'),
            'RF': RandomForestClassifier(n_estimators=200, max_depth=10, random_state=SEED, class_weight='balanced', n_jobs=-1),
            'XGBoost': XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=SEED, tree_method='hist'),
            'LightGBM': LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=SEED, class_weight='balanced', min_child_samples=20,force_row_wise=True, verbose=-1),
            'CatBoost': CatBoostClassifier(iterations=300, depth=6, random_seed=SEED, verbose=0),
        }
        TREES_MODELS = list(ml_models.keys()) 
        
        n_feats = X_tr_sc.shape[1]

        dl_models = {
            "LSTM":         LSTM(n_feats, num_classes),
            "CNN":          CNN(n_feats, num_classes),
            "ResNet":       ResNet(n_feats, num_classes), 
            "DenseNet":     DenseNet(n_feats, num_classes),  
            "Transformer":  Transformer(n_feats, num_classes), 
        }
        DL_MODELS = list(dl_models.keys())  

        def make_meta_learners():
            return {
                "Reptile":    GradientMetaLearner(n_feats, num_classes, algo="Reptile"),
                "MAML":       GradientMetaLearner(n_feats, num_classes, algo="MAML"),
                "FOMAML":     GradientMetaLearner(n_feats, num_classes, algo="FOMAML"),
                "Meta-SGD":   GradientMetaLearner(n_feats, num_classes, algo="Meta-SGD"),
                "ANIL":       GradientMetaLearner(n_feats, num_classes, algo="ANIL"),
                "BOIL":       GradientMetaLearner(n_feats, num_classes, algo="BOIL"),
                "ProtoNet":   ProtoNet(n_feats, num_classes),
            }
        META_MODELS = list(make_meta_learners().keys())

        # --- Training Models -------------------
        total_models = 0        
        if not META_ONLY:
            total_models += len(ml_models)
            total_models += len(dl_models)        
        total_models += len(META_MODELS) * len(K_SHOTS)        
        overall_pbar = tqdm(total=total_models, desc=f"{dataset_name}", unit="model")        
        model_results = {}        
        # ---------------- ML Models ----------------
        if not META_ONLY:
            ml_results = {}        
            for name, model in ml_models.items():
                overall_pbar.set_postfix(Model=name)
                output = run_pipeline(dataset_name, model, name, X_tr_sc, X_tr_t,
                                      y_tr, train_loader, X_te_df, X_te_sc, 
                                      y_te_np, le, feature_names, is_torch=False)
                ml_results.update(output)
                overall_pbar.update(1)        
            if ml_results : plot_xai_comparison(dataset_name, ml_results, flag="ML")        
            model_results.update(ml_results)        
        # ---------------- DL Models ----------------        
        if not META_ONLY:
            dl_results = {}        
            for name, model in dl_models.items():
                overall_pbar.set_postfix(Model=name)                
                output = run_pipeline(dataset_name, model, name, X_tr_sc, X_tr_t,
                                      y_tr, train_loader, X_te_df, X_te_sc, 
                                      y_te_np, le, feature_names, is_torch=True,
                                      val_loader=val_loader)
                dl_results.update(output)
                overall_pbar.update(1)        
            if dl_results : plot_xai_comparison(dataset_name, dl_results, flag="DL")        
            model_results.update(dl_results)        
        # ---------------- Meta-learning ---------------- 
        for k_shot in K_SHOTS:
            meta_results = {}  
            meta_learners = make_meta_learners()   # fresh models for each shot
            for name, model in meta_learners.items():        
                overall_pbar.set_postfix(Model=f"{name} ({k_shot}-shot)")        
                output = run_pipeline(dataset_name, model, name,X_tr_sc, X_tr_t, y_tr, 
                                      train_loader,  X_te_df, X_te_sc, y_te_np, le, 
                                      feature_names, k_shot, is_torch=True, is_meta=True,
                                  X_meta=X_tr_real if META_USE_REAL else None,
                                  y_meta=y_tr_real if META_USE_REAL else None)
                meta_results.update(output)
                overall_pbar.update(1)     
            if meta_results : plot_xai_comparison(dataset_name, meta_results, flag="META")  
            model_results.update(meta_results)   
              
        overall_pbar.close()        
        if model_results: plot_xai_comparison(dataset_name, model_results, flag="ALL")
        
        # ---------------- Save ----------------
        print(f"\nSaving {dataset_name} results...\n")
        res = pd.DataFrame(model_results).T
        res.insert(0, "dataset", dataset_name)
        res.to_csv(os.path.join(OUT_DIR, f"{dataset_name}_Results.csv"))
        if RUN_LOAFO and len(le.classes_) > 2:
            run_loafo(dataset_name, le, feature_names, X_tr_real, y_tr_real,
                      X_va_sc, y_va_np, X_te_sc, y_te_np)
        if RUN_HPO:
            run_hpo(dataset_name, le, X_tr_sc, y_tr, X_tr_real, y_tr_real,
                    X_va_sc, y_va_np, X_te_sc, y_te_np, feature_names)
        return res
    return None


# =========================================================
# MAIN
# =========================================================
RUN_LOAFO = False
RUN_HPO = False


def main():
    global RUN_LOAFO, RUN_HPO, EXPLAINABILITY, META_ONLY
    ap = argparse.ArgumentParser(description="Leakage-free IoT IDS benchmark (R1)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 42])
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS.keys()))
    ap.add_argument("--loafo", action="store_true", help="run the class-disjoint protocol")
    ap.add_argument("--hpo", action="store_true", help="run budget-matched tuning")
    ap.add_argument("--no-xai", action="store_true", help="skip SHAP/LIME (fast runs)")
    ap.add_argument("--meta-only", action="store_true")
    args = ap.parse_args()
    RUN_LOAFO, RUN_HPO = args.loafo, args.hpo
    EXPLAINABILITY = not args.no_xai
    META_ONLY = args.meta_only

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
                pd.concat(all_res).to_csv(os.path.join(OUTPUT_PATH, "ALL_Results_seeds.csv"),
                                          index=False)
    if all_res:
        df = pd.concat(all_res)
        cols = [c for c in df.columns if c not in ("dataset", "model")]
        df[cols] = df[cols].apply(pd.to_numeric, errors="coerce")
        num = [c for c in cols if c != "seed"]
        summ = df.groupby(["dataset", "model"])[list(num)].agg(["mean", "std", "count"])
        summ.to_csv(os.path.join(OUTPUT_PATH, "ALL_Results_mean_sd.csv"))
        print("Saved ALL_Results_seeds.csv and ALL_Results_mean_sd.csv")
    print("All datasets processed.")


if __name__ == "__main__":
    main()
