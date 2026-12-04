"""Supervised training loop for torch models and model factories
(shared by the main run, LOAFO and HPO).
"""

import os
import copy

import matplotlib.pyplot as plt
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from . import config
from .meta import GradientMetaLearner, ProtoNet
from .models import CNN, DenseNet, DenseNetH, LSTM, ResNet, ResNetH, Transformer


def train_torch(dataset_name, model, train_loader, epochs=config.NB_EPOCHES, 
                val_loader=None, patience=7, lr=0.001):
    name = f"{model.__class__.__name__}"
    device = config.DEVICE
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
    if not config.SAVE_PLOTS: return model
    # Plot losses
    plt.figure(figsize=config.MINSIZE)
    plt.plot(range(1, len(train_losses)+1), train_losses, label="Training Loss", linewidth=2)
    if len(val_losses) > 0:
        plt.plot(range(1, len(val_losses)+1), val_losses, label="Validation Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title(f"{name} Learning Curve")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    path_out = os.path.join(config.OUT_DIR, f"{dataset_name}_{name}_Loss_Curve.jpg")
    plt.savefig(path_out, dpi=600, format="jpg", bbox_inches="tight", facecolor="white")
    plt.show()

    return model


def make_ml(name, **kw):
    base = {
        'DT': lambda: DecisionTreeClassifier(max_depth=6, random_state=config.SEED, class_weight='balanced'),
        'RF': lambda: RandomForestClassifier(n_estimators=200, max_depth=10, random_state=config.SEED, class_weight='balanced', n_jobs=-1),
        'XGBoost': lambda: XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=config.SEED, tree_method='hist'),
        'LightGBM': lambda: LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=config.SEED, class_weight='balanced', min_child_samples=20, force_row_wise=True, verbose=-1),
        'CatBoost': lambda: CatBoostClassifier(iterations=300, depth=6, random_seed=config.SEED, verbose=0),
    }[name]()
    if kw: base.set_params(**kw)
    return base


def make_dl(name, n_feats, num_classes, **kw):
    if name == "ResNet" and kw: return ResNetH(n_feats, num_classes, **kw)
    if name == "DenseNet" and kw: return DenseNetH(n_feats, num_classes, **kw)
    return {"LSTM": LSTM, "CNN": CNN, "ResNet": ResNet, "DenseNet": DenseNet,
            "Transformer": Transformer}[name](n_feats, num_classes)


def make_meta(name, n_feats, num_classes, hidden=config.META_HIDDEN):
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
    torch.manual_seed(config.SEED)
    m = make_dl(name, X.shape[1], n_classes, **(dl_kw or {}))
    g = torch.Generator(); g.manual_seed(config.SEED)
    tl = DataLoader(TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)),
                    batch_size=batch, shuffle=True, generator=g)
    vl = DataLoader(TensorDataset(torch.tensor(X_va, dtype=torch.float32), torch.tensor(y_va, dtype=torch.long)),
                    batch_size=batch, shuffle=False)
    return train_torch("hpo", m, tl, val_loader=vl, lr=lr)
