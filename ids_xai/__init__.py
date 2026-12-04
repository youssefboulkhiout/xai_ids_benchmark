"""ids_xai -- leakage-free IoT intrusion-detection benchmark with XAI evaluation.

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

Modules
-------
config      hyper-parameters and shared run-time state
runtime     seeding, output folders, logging
data        dataset specs, loading + leakage guard, feature selection, SMOTE
models      DL architectures
meta        meta-learners, episodic sampling, meta-training
training    torch training loop, model factories
inference   prediction wrappers and performance metrics
xai         revised SHAP/LIME explanation-quality protocol (R1)
xai_legacy  first-version XAI metrics (not used; traceability only)
plotting    all figures
pipeline    per-model and per-dataset runs
protocols   LOAFO and HPO protocols
cli         command-line entry point
"""

__version__ = "1.0.0"
