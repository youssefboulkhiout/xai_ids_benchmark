"""Prediction wrappers and performance metrics shared by all model families."""

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score, f1_score, precision_score, recall_score,
    roc_auc_score,
)

from . import config


def get_predict_fn(model, model_name=None):
    # [FAIL] decide on the object type, not on the name: the first version
    # passed names such as "MAML (5-shot)" that matched neither list.
    if isinstance(model, nn.Module):
        def predict_fn(x):
            if isinstance(x, np.ndarray):
                x = torch.tensor(x, dtype=torch.float32)
            x = x.to(config.DEVICE)
            model.to(config.DEVICE)
            model.eval()
            with torch.no_grad():
                return torch.softmax(model(x), dim=1).cpu().numpy()
        return predict_fn
    else:
        return model.predict_proba


def evaluate_model(model, model_name, X, y_true, is_torch=False):
    if is_torch:
        X_tensor = torch.tensor(X, dtype=torch.float32).to(config.DEVICE)
        model = model.to(config.DEVICE)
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


def _predict(model, X):
    return get_predict_fn(model)(X).argmax(1)
