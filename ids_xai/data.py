"""Dataset specifications, loading/cleaning with the leakage guard, feature
selection and SMOTE balancing of the training split.
"""

import os
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif, SelectKBest
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import RandomOverSampler, SMOTE

from . import config
from .plotting import plot_feature_scores


@dataclass
class DatasetSpec:
    name: str
    folder: str = "datasets"
    csv_file: str = field(init=False)
    min_rows_per_class: int = config.MIN_ROWS_PER_CLASS
    max_rows_per_class: int = config.MAX_ROWS_PER_CLASS
    min_samples_per_class: int = config.MIN_SAMPLES_PER_CLASS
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
                  and any(k in _norm(c) for k in config.LEAK_KEYWORDS)]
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


def select_features(dataset_name, X_tr, X_va, X_te, y_tr, X_full, 
                    feature_names, k=config.SELECT_K_BEST, score_func=f_classif):    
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
        .to_csv(os.path.join(config.OUT_DIR, "Selected_Features.csv"), index=False)
        
    plot_feature_scores(dataset_name, selected, scores, score_func.__name__)
    return X_tr_new, X_va_new, X_te_new, X_full_new, selected, selector


def apply_smote_if_needed(le: LabelEncoder, X_train, y_train,
                          min_rows_per_class=config.MIN_ROWS_PER_CLASS,
                          random_state=None):
    """
    Oversample the TRAINING split only, and only for classes whose sample
    count is below `min_rows_per_class`. Classes already at/above the
    threshold are left untouched. Falls back to RandomOverSampler if SMOTE's
    k-NN interpolation cannot run (e.g. a class with a single sample).
    """
    # [SEED] default bound at call time (a default of SEED is frozen at import = 42)
    if random_state is None: random_state = config.SEED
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
