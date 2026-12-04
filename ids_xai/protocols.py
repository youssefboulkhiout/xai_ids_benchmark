"""Optional protocols: leave-one-attack-family-out (--loafo) and
budget-matched hyper-parameter optimisation (--hpo).
"""

import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

from . import config
from .data import apply_smote_if_needed
from .inference import _predict
from .meta import train_meta
from .runtime import set_all_seeds
from .training import _fit_supervised, family_of, make_meta


def run_loafo(dataset_name, le, feature_names, X_tr, y_tr, X_va, y_va, X_te, y_te):
    """For each of the LOAFO_N_FAMILIES largest attack families F:
    remove F from training (and from the validation set used for early
    stopping); then give K' labelled flows of F (from the training split,
    disjoint from the test split) to every model:
      ML/DL  : re-fitted from scratch on base + K' flows (SMOTE to T as usual)
      Meta   : meta-trained on base classes only; adapted on a support set of
               ADAPT_SHOTS flows per base class + the K' flows of F
    and measure recall on F, the benign false-positive rate and macro-F1."""
    config.SAVE_PLOTS = False
    C = len(le.classes_)
    benign = int(np.where(le.classes_ == "benign")[0][0]) if "benign" in le.classes_ else None
    counts = pd.Series(y_tr).value_counts()
    fams = [int(c) for c in counts.index if c != benign][:config.LOAFO_N_FAMILIES]
    rows = []
    for Fc in fams:
        base = y_tr != Fc
        pool = np.where(y_tr == Fc)[0]
        va_keep = y_va != Fc
        for kp in config.LOAFO_SHOTS:
            rng = np.random.default_rng(config.SEED + kp)
            pick = rng.choice(pool, size=min(kp, len(pool)), replace=False)
            X_sup = np.concatenate([X_tr[base], X_tr[pick]]); y_sup = np.concatenate([y_tr[base], y_tr[pick]])
            for name in config.LOAFO_MODELS:
                t0 = time.time()
                set_all_seeds(config.SEED)
                try:
                    if family_of(name) == "Meta":
                        m = make_meta(name, X_tr.shape[1], C)
                        Xb, yb = X_tr[base], y_tr[base]
                        sidx = np.concatenate([rng.choice(np.where(yb == c)[0],
                                    size=min(int(np.sum(yb == c)), config.ADAPT_SHOTS), replace=False)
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
                    rows.append(dict(seed=config.SEED, dataset=dataset_name, held_out=le.classes_[Fc],
                                     k_prime=len(pick), model=name, family=family_of(name),
                                     recall_F=recF, benign_FPR=fpr,
                                     macro_f1=f1_score(y_te, yp, average='macro', zero_division=0),
                                     time_sec=time.time() - t0))
                    print(f"  [LOAFO] {dataset_name} F={le.classes_[Fc]} K'={len(pick)} {name}: "
                          f"recall_F={recF:.3f} FPR={fpr:.4f}")
                except Exception as e:
                    print(f"  [LOAFO] {name} failed for F={le.classes_[Fc]}: {e}")
            pd.DataFrame(rows).to_csv(os.path.join(config.OUT_DIR, f"{dataset_name}_LOAFO.csv"), index=False)
    config.SAVE_PLOTS = True
    return pd.DataFrame(rows)


def run_hpo(dataset_name, le, X_tr, y_tr, X_tr_real, y_tr_real, X_va, y_va, X_te, y_te,
            feature_names):
    """Optuna TPE, HPO_TRIALS trials and the same wall-clock cap per model,
    objective = validation macro-F1; best configuration refitted and scored on
    the test split next to the default configuration."""
    import optuna
    config.SAVE_PLOTS = False
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    C = len(le.classes_); rows = []
    def score(m, X, y): return f1_score(y, _predict(m, X), average='macro', zero_division=0)

    def build(name, p):
        fam = family_of(name)
        if fam == "ML":
            return _fit_supervised(name, X_tr, y_tr, X_va, y_va, C, ml_kw=p)
        if fam == "DL":
            dl = {k: v for k, v in p.items() if k not in ("lr", "batch")}
            return _fit_supervised(name, X_tr, y_tr, X_va, y_va, C, dl_kw=dl,
                                   lr=p.get("lr", 1e-3), batch=p.get("batch", 256))
        old = (config.META_LR, config.INNER_LR)
        config.META_LR, config.INNER_LR = p.get("meta_lr", config.META_LR), p.get("inner_lr", config.INNER_LR)
        try:
            m = make_meta(name, X_tr.shape[1], C, hidden=p.get("hidden", config.META_HIDDEN))
            return train_meta(dataset_name, m, X_tr_real, y_tr_real, k_shot=20)
        finally:
            config.META_LR, config.INNER_LR = old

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

    for name in config.HPO_MODELS:
        Xv = X_va
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=config.SEED))
        study.optimize(lambda t: score(build(name, space(name, t)), Xv, y_va),
                       n_trials=config.HPO_TRIALS, timeout=config.HPO_TIMEOUT_SEC, catch=(Exception,))
        set_all_seeds(config.SEED)
        default = build(name, {})
        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        best_p = study.best_params if done else {}     # no completed trial -> default
        tuned = build(name, best_p) if done else default
        rows.append(dict(seed=config.SEED, dataset=dataset_name, model=name, family=family_of(name),
                         trials=len(done), best_val_f1=study.best_value if done else np.nan,
                         test_f1_default=score(default, X_te, y_te),
                         test_f1_tuned=score(tuned, X_te, y_te),
                         best_params=str(best_p)))
        print(f"  [HPO] {dataset_name} {name}: default {rows[-1]['test_f1_default']:.4f} "
              f"-> tuned {rows[-1]['test_f1_tuned']:.4f} ({len(study.trials)} trials)")
        pd.DataFrame(rows).to_csv(os.path.join(config.OUT_DIR, f"{dataset_name}_HPO.csv"), index=False)
    config.SAVE_PLOTS = True
    return pd.DataFrame(rows)
