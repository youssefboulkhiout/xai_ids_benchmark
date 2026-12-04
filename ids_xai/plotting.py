"""All figures: dataset overviews, projections, confusion matrices, ROC,
feature importance, SHAP/LIME plots and XAI comparison plots.
"""

import os

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.preprocessing import label_binarize, LabelEncoder
import shap

from . import config
from .inference import get_predict_fn


def plot_feature_scores(dataset_name, selected, scores,
                        score_func_name="f_classif", top_k=None):    
    print("plot_feature_scores()...") 
    if top_k is None: top_k = len(selected)
    top_kk = min(top_k, config.N_TOP_FEATURES_SHOW)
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
    plt.figure(figsize=(config.MINSIZE[0], 1+top_kk*.25))         
    plt.barh(range(len(plot_scores)), plot_scores, 
             color=colors, edgecolor="black", alpha=0.9)    
    plt.yticks(range(len(plot_scores)), features)
    plt.grid(axis="x", linestyle="--", alpha=0.3)
    plt.title(f"Feature Scores ({dataset_name})")
    plt.xlabel(f"Log({score_func_name} Score)")
    plt.ylabel("Feature")
    plt.tight_layout()    
    # Save
    path_out = os.path.join(config.OUT_DIR, f"{dataset_name}_Feature_Log(Score).jpg")
    plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
    plt.show() 
    plt.close()


# ---------------- Meta-training routines ----------------
def plot_meta_loss(dataset_name, model_name, losses, title, n_points=50):
    if not config.SAVE_PLOTS: return
    plt.figure(figsize=config.MINSIZE)  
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
    path_out = os.path.join(config.OUT_DIR, f"{dataset_name}_{model_name}_Loss_Curve.jpg")
    plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
    plt.show()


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
        fig, ax = plt.subplots(figsize=config.FIGSIZE)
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
        path_out = os.path.join(config.OUT_DIR, f"{dataset_name}_Dataset_splits.jpg")
        plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
        plt.show()
    except Exception as e: print(f"Could not plot figure: {e}")

    try:
        fig, ax = plt.subplots(figsize=config.FIGSIZE)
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
        path_out = os.path.join(config.OUT_DIR, f"{dataset_name}_Distribution.jpg")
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
        plt.figure(figsize=config.MAXSIZE)
        sns.heatmap(corr, cmap="seismic", center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8} )
        plt.title("Feature Correlation Heatmap")
        plt.xticks(rotation=60, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        path_out = os.path.join(config.OUT_DIR, f"{dataset_name}_Feature_Correlation_Heatmap.jpg")
        plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
        plt.show()
    except Exception as e: print(f"Could not plot figure: {e}")


def plot_anomaly_distribution(dataset_name, scores):
    print("plot_anomaly_distribution() ...")
    try:
        plt.figure(figsize=config.MINSIZE)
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
        path_out = os.path.join(config.OUT_DIR, f"{dataset_name}_Anomaly_Scores.jpg")
        plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
        plt.show()
    except Exception as e: print(f"Could not plot figure: {e}")


def plot_pca_projection(dataset_name, X_test_sc, y_test, le:LabelEncoder):
    print("plot_pca_projection()...")
    try:
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_test_sc)
        plt.figure(figsize=config.MINSIZE)
        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_test, cmap="tab10", alpha=0.7, s=35)
        cbar = plt.colorbar(scatter, ticks=range(len(le.classes_)))
        cbar.ax.set_yticklabels(le.classes_)
        plt.title("PCA Projection – Test Set")
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.tight_layout()
        path_out = os.path.join(config.OUT_DIR, f"{dataset_name}_PCA_Projection.jpg")
        plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
        plt.show()
    except Exception as e: print(f"Could not plot figure: {e}")


def plot_tsne_projection(dataset_name, X_test_sc, y_test, le:LabelEncoder):
    print("plot_tsne_projection()...")
    try:
        perplexity = min(30, max(2, len(X_test_sc) - 1))  # perplexity must be < n_samples
        tsne = TSNE(n_components=2, perplexity=perplexity, random_state=config.SEED)
        X_tsne = tsne.fit_transform(X_test_sc)
        plt.figure(figsize=config.MINSIZE)
        scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y_test, cmap="tab10", alpha=0.7, s=35)
        cbar = plt.colorbar(scatter, ticks=range(len(le.classes_)))
        cbar.ax.set_yticklabels(le.classes_)
        plt.title("t-SNE Projection – Attack Clusters")
        plt.xlabel("t-SNE Dimension 1")
        plt.ylabel("t-SNE Dimension 2")
        plt.tight_layout()
        path_out = os.path.join(config.OUT_DIR, f"{dataset_name}_t-SNE_Projection.jpg")
        plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
        plt.show()
    except Exception as e: print(f"Could not plot figure: {e}")


def plot_confusion_matrix(dataset_name, y_test, y_pred, classes, model_name):
    print(f"\t plot_confusion_matrix({model_name})...")
    try:
        plt.figure(figsize=config.FIGSIZE)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap( cm, annot=True, fmt="d", cmap="icefire", xticklabels=classes,
            yticklabels=classes, cbar=True, linewidths=0.5, linecolor="gray")
        plt.title(f"Confusion Matrix ({model_name})")
        plt.xlabel("Predicted")
        plt.xticks(rotation=60, ha="right")
        plt.ylabel("True")
        plt.tight_layout()
        path_out = os.path.join(config.OUT_DIR, f"{dataset_name}_Confusion_Matrix_{model_name}.jpg")
        plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
        plt.show()
    except Exception as e: print(f"Could not plot figure: {e}")


def plot_multiclass_roc(dataset_name, y_test, y_prob, classes, model_name):
    print(f"\t plot_multiclass_roc({model_name})...")
    try:
        y_test_bin = label_binarize(y_test, classes=np.unique(y_test))
        plt.figure(figsize=config.MINSIZE)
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
        path_out = os.path.join(config.OUT_DIR, f"{dataset_name}_Multiclass_ROC_{model_name}.jpg")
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
        idx = np.argsort(importances)[-config.N_TOP_FEATURES_SHOW:]
        vals = importances[idx]
        names = np.array(feature_names)[idx]
        norm = plt.Normalize(vals.min(), vals.max())
        colors = plt.cm.viridis_r(norm(vals))
        plt.figure(figsize=config.FIGSIZE)
        plt.barh(range(len(idx)), vals, color=colors, edgecolor="black", alpha=0.9)
        plt.yticks(range(len(idx)), names)
        plt.title(f"Feature Importance ({model_name})")
        plt.grid(axis="x", linestyle="--", alpha=0.3)
        plt.xlabel("Score")
        plt.ylabel("Importance")
        plt.tight_layout()
        path_out = os.path.join(config.OUT_DIR, f"{dataset_name}_Feature_Importance_{model_name}.jpg")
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
                idx = np.argsort(np.abs(shap_val))[::-1][:config.N_TOP_FEATURES_SHOW]
                shap_val = shap_val[idx]
                max_val = np.max(np.abs(shap_val))
                if max_val != 0: shap_val_norm = shap_val / max_val
                else: shap_val_norm = shap_val
                #labels = np.array([f"{f} <= {v:.3f}" for f, v in zip(feature_names, feature_values)])[idx]
                feature_names_sel = np.array(feature_names)[idx]
                labels = np.array([f"{f} <= {v:.3f}" for f, v in zip(feature_names_sel, shap_val_norm)])
                colors = ["green" if v > 0 else "red" for v in shap_val_norm]
                plt.figure(figsize=config.FIGSIZE)
                plt.barh(range(len(shap_val_norm)), shap_val_norm, color=colors, alpha=0.9)#edgecolor="black", 
                plt.yticks(range(len(shap_val_norm)), labels)
                plt.gca().invert_yaxis()
                plt.axvline(0, color="black", linewidth=1)
                plt.title(f"SHAP Explanation ({model_name})")
                plt.grid(axis="x", linestyle="--", alpha=0.3)
                plt.tight_layout()
                path_out = os.path.join(config.OUT_DIR, f"{dataset_name}_SHAP_Explanation_{model_name}.jpg")
                plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
                plt.show()
            except Exception as e: print(f"SHAP Explanation failed: {e}")
        # 2) LIME 
        if lime_exp is not None:
            try:
                fig = lime_exp.as_pyplot_figure()
                fig.set_size_inches(config.FIGSIZE)
                plt.axvline(0, color="black", linewidth=1)
                plt.title(f"LIME Explanation ({model_name})")
                plt.grid(axis="x", linestyle="--", alpha=0.3)
                plt.tight_layout()
                path_out = os.path.join(config.OUT_DIR, f"{dataset_name}_LIME_Explanation_{model_name}.jpg")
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
                class_names=class_names,max_display=config.N_TOP_FEATURES_SHOW,show=False)
            plt.gcf().set_size_inches(config.FIGSIZE)
            ax = plt.gcf().axes[0]
            if class_names:
                ax.legend(title="Attack_type".title(),loc="lower right",bbox_to_anchor=(1.1, 0))
            ax.set_xlabel('mean(|SHAP value|)')
            plt.title(f"SHAP Feature Importance ({model_name})")
            plt.tight_layout()
            path_out = os.path.join(config.OUT_DIR, f"{dataset_name}_SHAP_Feature_Importance_{model_name}.jpg")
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
            plt.figure(figsize=config.FIGSIZE)
            plt.barh(range(len(vals)),vals,color=colors,edgecolor="black",alpha=0.9)
            plt.yticks(range(len(vals)), names)
            plt.title(f"LIME Feature Importance ({model_name})")
            plt.xlabel("Importance")
            plt.grid(axis="x", linestyle="--", alpha=0.3)
            plt.tight_layout()
            path_out = os.path.join(config.OUT_DIR,f"{dataset_name}_LIME_Importance_{model_name}.jpg")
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
                    max_display=config.N_TOP_FEATURES_SHOW, show=False ) 
                plt.gcf().set_size_inches(config.TALSIZE)
                plt.title(f"SHAP Beeswarm ({model_name})") 
                path_out = os.path.join(config.OUT_DIR, f"{dataset_name}_SHAP_Beeswarm_{model_name}.jpg")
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
                    max_display=config.N_TOP_FEATURES_SHOW,show=False)
                plt.gcf().set_size_inches(config.TALSIZE)
                plt.title(f"LIME Beeswarm ({model_name})")
                path_out = os.path.join(config.OUT_DIR,f"{dataset_name}_LIME_Beeswarm_{model_name}.jpg")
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
                shap.plots.waterfall(exp, max_display=config.N_TOP_FEATURES_SHOW, show=False)
                plt.gcf().set_size_inches(config.TALSIZE)
                plt.title(f"SHAP Waterfall ({model_name}) | true={true_label}", loc="left")
                plt.tight_layout()
                path_out = os.path.join(config.OUT_DIR,f"{dataset_name}_SHAP_Waterfall_{model_name}.jpg")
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
                shap.plots.waterfall(exp, max_display=config.N_TOP_FEATURES_SHOW, show=False)
                plt.gcf().set_size_inches(config.TALSIZE)
                plt.title(f"LIME Waterfall ({model_name}) | true={true_label}", loc="left")
                plt.tight_layout()
                path_out = os.path.join(config.OUT_DIR, f"{dataset_name}_LIME_Waterfall_{model_name}.jpg")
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
            idx = np.argsort(np.abs(sv))[-config.N_TOP_FEATURES_SHOW:]
            idx = idx[np.argsort(sv[idx])]
            sv = sv[idx]
            fn = np.array(fn)[idx]
            shap.decision_plot(base, sv, feature_names=fn, show=False)
            plt.gcf().set_size_inches(config.FIGSIZE)
            plt.title(f"SHAP Decision Plot – {class_name} ({model_name})")
            plt.tight_layout()
            path_out = os.path.join(config.OUT_DIR,f"{dataset_name}_SHAP_Decision_Plot_{model_name}.jpg")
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
                idx = np.argsort(np.abs(lime_sv))[-config.N_TOP_FEATURES_SHOW:]
                idx = idx[np.argsort(lime_sv[idx])[::-1]]
                sv = lime_sv[idx]
                fn = np.array(feature_names)[idx]
                shap.decision_plot(base, sv, feature_names=fn, show=False)
                plt.gcf().set_size_inches(config.FIGSIZE)
                plt.title(f"LIME Decision Plot – {class_name} ({model_name})")
                plt.tight_layout()
                path_out = os.path.join(config.OUT_DIR,f"{dataset_name}_LIME_Decision_Plot_{model_name}.jpg")
                plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
                plt.show()
    except Exception as e: print(f"Decision plotting failed : {e}") 


def plot_xai_comparison(dataset_name, model_results, flag="ML"):
    print("plot_xai_comparison()...")
    # CONFIG
    metrics = ['Fidelity', 'Stability', 'Sparsity', 'Infidelity',
               'Comprehensiveness', 'Sufficiency']
    methods = ['shap', 'lime']
    perf_metrics = ['accuracy', 'AUC', 'f1_score']
    df = pd.DataFrame(model_results).T
    
    if config.EXPLAINABILITY: 
        # 1. BAR PLOTS (SHAP vs LIME per metric)       
        for metric in metrics:
            try:
                plt.figure(figsize=config.MINSIZE)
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
                plt.savefig(os.path.join(config.OUT_DIR, f"{dataset_name}_XAI_{metric}_Comparison_{flag}.jpg"),dpi=600, format="jpg")
                plt.show()
            except Exception as e: print(f"[BAR] {metric} error: {e}")
            
        # 2. LINE PLOTS (ALL METRICS)
        try:
            plt.figure(figsize=config.MINSIZE)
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
            plt.savefig(os.path.join(config.OUT_DIR, f"{dataset_name}_XAI_All_Metrics_{flag}.jpg"),dpi=600, format="jpg")
            plt.show()
        except Exception as e:print(f"[LINE] metrics error: {e}")
        
        # 3. RADAR PLOTS (SHAP / LIME)
        for method in methods:
            try:
                angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
                angles += angles[:1]
                fig, ax = plt.subplots(subplot_kw=dict(polar=True), figsize=config.MINSIZE)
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
                plt.savefig(os.path.join(config.OUT_DIR, f"{dataset_name}_XAI_{method.upper()}_Radar_{flag}.jpg"),dpi=600, format="jpg")
                plt.show()
            except Exception as e: print(f"[RADAR] {method} error: {e}")

    # 4. MODEL PERFORMANCE
    try:
        plt.figure(figsize=config.MINSIZE)
        for metric in perf_metrics:
            if metric in df.columns:
                plt.plot(df.index, df[metric], marker='o', label=metric)
        plt.xticks(rotation=45)
        plt.ylabel("Score")
        plt.title(f"Model Performance Comparison ({flag})")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(config.OUT_DIR, f"{dataset_name}_Model_Performance_{flag}.jpg"),dpi=600, format="jpg")
        plt.show()
    except Exception as e: print(f"[PERF] error: {e}")
