"""Per-model pipeline (train -> evaluate -> explain -> plot) and per-dataset run."""

import os
import time
import re

import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from . import config
from .data import apply_smote_if_needed, DATASETS, load_dataset, select_features
from .inference import evaluate_model, get_predict_fn
from .meta import GradientMetaLearner, ProtoNet, train_meta
from .models import CNN, DenseNet, LSTM, ResNet, Transformer
from .plotting import (
    plot_anomaly_distribution, plot_beeswarm_xai, plot_confusion_matrix,
    plot_data_distribution, plot_dataset_heatmap, plot_decision_xai,
    plot_explanation_xai, plot_feature_importance, plot_feature_importance_xai,
    plot_multiclass_roc, plot_pca_projection, plot_tsne_projection, plot_waterfall_xai,
    plot_xai_comparison,
)
from .protocols import run_hpo, run_loafo
from .runtime import set_all_seeds, set_output_dir
from .training import train_torch
from .xai import evaluate_explanations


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
    n_xai = min(config.XAI_N_INSTANCES, len(X_test_sc))
    X_sample = X_test_sc[:n_xai]
    lime_idx = min(config.LIME_SAMPLE_SIZE, n_xai - 1)
    xai = {k: np.nan for k in ["feature_agreement", "rank_correlation", "shap_fidelity",
        "lime_fidelity", "shap_infidelity", "lime_infidelity", "shap_sparsity",
        "lime_sparsity", "shap_stability", "lime_stability", "shap_comprehensiveness",
        "lime_comprehensiveness", "shap_sufficiency", "lime_sufficiency", "lime_r2",
        "xai_n_instances"]}
    shap_values, lime_exp, lime_explainer = None, None, None

    # -------- Explainability ([XAI] revised protocol) --------
    if config.EXPLAINABILITY:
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
        'seed': config.SEED,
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
    if config.EXPLAINABILITY and shap_values is not None and lime_exp is not None:
        X_test = X_test.iloc[:len(shap_values)]
        plot_feature_importance_xai(dataset_name, new_name, X_test, shap_values, lime_exp, class_names=class_names)
        plot_beeswarm_xai(dataset_name, new_name, X_test, shap_values, lime_explainer, X_test_sc,
                          predict_fn=predict_fn, n_samples=min(30, len(X_test)))
        plot_waterfall_xai(dataset_name, new_name, X_test, y_test_np, le, config.WATERFALL_INSTANCE_IDX, shap_values,
                       lime_exp, X_test_sc, predict_fn=predict_fn)
        plot_decision_xai(dataset_name, new_name, model, X_test, X_test_sc, shap_values, lime_exp,
                      sample_idx=lime_idx, class_names=class_names)
        plot_explanation_xai(dataset_name, shap_values, X_test, lime_exp, new_name, sample_idx=lime_idx)
    return m_results


def run_dataset(dataset_name: str, seed: int = config.SEED):
    set_all_seeds(seed)                         # [SEED]
    rep = (60 - len(dataset_name)) // 2
    print("\n" + "=" * rep + f" {dataset_name} " + "=" * rep)
    out_dir = set_output_dir(dataset_name)
    print(f"Results will be saved to: {out_dir}")
    
    spec = DATASETS[dataset_name]
    rng = np.random.default_rng(config.SEED)    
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
            .to_csv(os.path.join(config.OUT_DIR, "Class_Mapping.csv"), index=False)
        import json
        cfg = {k: v for k, v in vars(config).items() if k.isupper()
               and isinstance(v, (int, float, str, bool, list, tuple))}
        cfg.update(dataset=spec.name, label_column=spec.label_column,
                   drop_columns=list(spec.drop_columns), leak_columns=list(spec.leak_columns),
                   kept_features=list(feature_names))
        with open(os.path.join(config.OUT_DIR, "Run_Config.json"), "w") as fh:
            json.dump(cfg, fh, indent=2, default=str)
        
        # --- Spliting -------------------------
        tr_rat, va_rat, te_rat = config.SPLIT_COEF
        new_rat = va_rat / (tr_rat + va_rat)
        indices = np.arange(len(X))        
        try:
            tr_va_idx, te_idx = train_test_split(indices, test_size=te_rat, stratify=y, random_state=config.SEED)
            tr_idx, va_idx = train_test_split(tr_va_idx, test_size=new_rat, stratify=y[tr_va_idx], random_state=config.SEED)
        except ValueError:
            tr_va_idx, te_idx = train_test_split(indices, test_size=te_rat, random_state=config.SEED)
            tr_idx, va_idx = train_test_split(tr_va_idx, test_size=new_rat, random_state=config.SEED)
        
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]
        X_te, y_te = X[te_idx], y[te_idx]

        # --- Feature selection (SelectKBest, fitted on train split) ---
        X_tr, X_va, X_te, X, feature_names, selector = select_features(
            dataset_name, X_tr, X_va, X_te, y_tr, X, feature_names, k=config.SELECT_K_BEST)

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
        
        g = torch.Generator(); g.manual_seed(config.SEED)                  # [SEED]
        train_loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=256, shuffle=True,
                                  generator=g)
        val_loader = DataLoader(TensorDataset(X_va_t, y_va_t), batch_size=256, shuffle=False)
        num_classes = len(np.unique(y_tr))
        
        # --- Isolation forest -------------------
        iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=config.SEED, n_jobs=-1)
        iso.fit(X_tr_sc)
        anomaly_scores = iso.decision_function(X_te_sc)
        
        # --- General plots -------------------
        plot_data_distribution(dataset_name, X, y,  tr_idx, va_idx, te_idx, le, isML=False)
        plot_dataset_heatmap(dataset_name, X, y, y_labels, feature_names, max_features=config.N_TOP_FEATURES_SHOW)
        plot_anomaly_distribution(dataset_name, anomaly_scores)
        
        if config.EXPLAINABILITY: 
            plot_pca_projection(dataset_name, X_te_sc, y_te, le)
            plot_tsne_projection(dataset_name, X_te_sc, y_te, le)
        
        # --- Models -------------------
        print("\nTraining Models...")

        ml_models = {
            'DT': DecisionTreeClassifier(max_depth=6, random_state=config.SEED, class_weight='balanced'),
            'RF': RandomForestClassifier(n_estimators=200, max_depth=10, random_state=config.SEED, class_weight='balanced', n_jobs=-1),
            'XGBoost': XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=config.SEED, tree_method='hist'),
            'LightGBM': LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=config.SEED, class_weight='balanced', min_child_samples=20,force_row_wise=True, verbose=-1),
            'CatBoost': CatBoostClassifier(iterations=300, depth=6, random_seed=config.SEED, verbose=0),
        }
        config.TREES_MODELS = list(ml_models.keys()) 
        
        n_feats = X_tr_sc.shape[1]

        dl_models = {
            "LSTM":         LSTM(n_feats, num_classes),
            "CNN":          CNN(n_feats, num_classes),
            "ResNet":       ResNet(n_feats, num_classes), 
            "DenseNet":     DenseNet(n_feats, num_classes),  
            "Transformer":  Transformer(n_feats, num_classes), 
        }
        config.DL_MODELS = list(dl_models.keys())  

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
        config.META_MODELS = list(make_meta_learners().keys())

        # --- Training Models -------------------
        total_models = 0        
        if not config.META_ONLY:
            total_models += len(ml_models)
            total_models += len(dl_models)        
        total_models += len(config.META_MODELS) * len(config.K_SHOTS)        
        overall_pbar = tqdm(total=total_models, desc=f"{dataset_name}", unit="model")        
        model_results = {}        
        # ---------------- ML Models ----------------
        if not config.META_ONLY:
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
        if not config.META_ONLY:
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
        for k_shot in config.K_SHOTS:
            meta_results = {}  
            meta_learners = make_meta_learners()   # fresh models for each shot
            for name, model in meta_learners.items():        
                overall_pbar.set_postfix(Model=f"{name} ({k_shot}-shot)")        
                output = run_pipeline(dataset_name, model, name,X_tr_sc, X_tr_t, y_tr, 
                                      train_loader,  X_te_df, X_te_sc, y_te_np, le, 
                                      feature_names, k_shot, is_torch=True, is_meta=True,
                                  X_meta=X_tr_real if config.META_USE_REAL else None,
                                  y_meta=y_tr_real if config.META_USE_REAL else None)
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
        res.to_csv(os.path.join(config.OUT_DIR, f"{dataset_name}_Results.csv"))
        if config.RUN_LOAFO and len(le.classes_) > 2:
            run_loafo(dataset_name, le, feature_names, X_tr_real, y_tr_real,
                      X_va_sc, y_va_np, X_te_sc, y_te_np)
        if config.RUN_HPO:
            run_hpo(dataset_name, le, X_tr_sc, y_tr, X_tr_real, y_tr_real,
                    X_va_sc, y_va_np, X_te_sc, y_te_np, feature_names)
        return res
    return None
