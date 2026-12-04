"""XAI metric functions of the FIRST submitted version.

NOT used any more; kept only for traceability of the first-version results.
The revised protocol is ids_xai.xai.evaluate_explanations().
"""

import numpy as np
from scipy.stats import spearmanr
import torch

from . import config
from .inference import get_predict_fn


def explanation_fidelity(model, model_name=None, shap_explainer=None, shap_values=None,
                        lime_explainer=None, X_sample=None, feature_names=None,
                        num_samples=config.LIME_SAMPLE_SIZE):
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
                          X_sample=None, noise=0.01, random_state=config.SEED, lime_samples=config.LIME_SAMPLE_SIZE):
    shap_stability = 0.0
    lime_stability = 0.0
    np.random.seed(random_state)
    torch.manual_seed(random_state)
    # ---------------- SHAP STABILITY ---------------------
    if shap_explainer is not None and X_sample is not None:
        try:
            if model_name in config.DL_MODELS:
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
                    num_features=config.N_TOP_FEATURES_SHOW)
                exp2 = lime_explainer.explain_instance(x_noisy, predict_fn,
                    num_features=config.N_TOP_FEATURES_SHOW)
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
                      X_sample=None, feature_names=None, top_k=config.N_TOP_FEATURES_SHOW):    
    shap_comprehensiveness = 0.0
    lime_comprehensiveness = 0.0
    # ---------------- SHAP COMPREHENSIVENESS ---------------------
    if shap_explainer is not None and X_sample is not None:
        try:
            predict_fn = get_predict_fn(model, model_name)
            if model_name in config.DL_MODELS:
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
            if model_name in config.DL_MODELS:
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
                          X_sample=None, feature_names=None, noise=0.01, lime_samples=config.LIME_SAMPLE_SIZE):
    shap_infidelity = 0.0
    lime_infidelity = 0.0
    # ---------------- SHAP INFIDELITY ---------------------
    if shap_explainer is not None and X_sample is not None:
        try:
            predict_fn = get_predict_fn(model, model_name)
            if model_name in config.DL_MODELS:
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


def feature_agreement(shap_values, lime_exp, feature_names, top_k=config.N_TOP_FEATURES_SHOW):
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
