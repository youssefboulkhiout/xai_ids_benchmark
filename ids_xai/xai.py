"""[XAI] Revised explanation-quality protocol (R1), used for all reported results."""

import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import shap
from lime.lime_tabular import LimeTabularExplainer

from . import config
from .inference import get_predict_fn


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
    if name in config.TREES_MODELS and name != "CatBoost":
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
                                     num_samples=config.XAI_LIME_SAMPLES)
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
    rs = np.random.default_rng(config.SEED)
    predict_fn = get_predict_fn(model, name)
    n, d = X_eval.shape
    bg_idx = rs.choice(len(X_train_sc), size=min(config.XAI_BACKGROUND, len(X_train_sc)), replace=False)
    background = X_train_sc[bg_idx]
    lime_bg = X_train_sc[rs.choice(len(X_train_sc), size=min(5000, len(X_train_sc)), replace=False)]
    lime_explainer = LimeTabularExplainer(lime_bg, feature_names=feature_names,
        class_names=class_names, mode="classification", discretize_continuous=False,
        sample_around_instance=True, random_state=config.SEED)
    lime_scale = getattr(lime_explainer.scaler, "scale_", np.ones(d))

    P = predict_fn(X_eval); cls = P.argmax(1); f = P[np.arange(n), cls]
    X_noisy = X_eval + rs.normal(0, config.XAI_NOISE, X_eval.shape)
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
            w, lp, r2, exp = _lime_vector(lime_explainer, X_eval[i], predict_fn, cls[i], d, config.SEED + i)
            w2, _, _, _ = _lime_vector(lime_explainer, X_noisy[i], predict_fn, cls[i], d, config.SEED + i)
            W[i] = w; rec["lime_fidelity"][i] = (f[i] - lp) ** 2; rec["lime_r2"][i] = r2
            rec["lime_stability"][i] = 0.5 * np.abs(_l1n(w) - _l1n(w2)).sum()
            if i == min(config.LIME_SAMPLE_SIZE, n - 1): lime_exp_plot = exp
        lime_ok = True
    except Exception as e:
        print(f"  LIME failed for {model_label}: {e}  -> LIME metrics set to NaN")

    # ---- shared metrics ----
    for i in range(n):
        x, c = X_eval[i], cls[i]
        I = rs.normal(0, config.XAI_NOISE, (config.XAI_N_PERTURB, d))
        delta = f[i] - f_c(x[None, :] - I, c)
        for tag, phi, ok in (("shap", PHI[i], shap_ok), ("lime", W[i] / lime_scale, lime_ok)):
            if not ok: continue
            rec[f"{tag}_infidelity"][i] = np.mean((I @ phi - delta) ** 2)
            a = np.abs(phi); m = a.max()
            rec[f"{tag}_sparsity"][i] = np.mean(a / m < config.XAI_SPARSITY_EPS) if m > 0 else np.nan
            top = np.argsort(-a)[:config.XAI_TOP_K]
            x_del = x.copy(); x_del[top] = 0.0
            x_keep = np.zeros_like(x); x_keep[top] = x[top]
            pr = f_c(np.stack([x_del, x_keep]), c)
            rec[f"{tag}_comprehensiveness"][i] = f[i] - pr[0]
            rec[f"{tag}_sufficiency"][i] = f[i] - pr[1]
        if shap_ok and lime_ok:
            wl = W[i] / lime_scale
            K = min(config.XAI_AGREE_K, max(1, d // 3))   # avoid a trivial overlap when d is small
            ts = set(np.argsort(-np.abs(PHI[i]))[:K])
            tl = set(np.argsort(-np.abs(wl))[:K])
            rec["feature_agreement"][i] = len(ts & tl) / K
            rho = spearmanr(np.abs(PHI[i]), np.abs(wl)).correlation
            rec["rank_correlation"][i] = rho if np.isfinite(rho) else np.nan

    # per-instance records -> CSV (used for instance-level paired tests)
    inst = pd.DataFrame(rec); inst.insert(0, "pred_class", cls); inst.insert(0, "test_index", np.arange(n))
    inst.to_csv(os.path.join(config.OUT_DIR, f"{dataset_name}_{model_label}_XAI_instances.csv"), index=False)
    metrics = {k: float(np.nanmean(v)) if np.isfinite(v).any() else np.nan for k, v in rec.items()}
    metrics["xai_n_instances"] = n
    return metrics, (PHI if shap_ok else None), lime_exp_plot, lime_explainer
