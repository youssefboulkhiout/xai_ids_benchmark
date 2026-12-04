"""Meta-learners (Reptile, MAML, FOMAML, Meta-SGD, ANIL, BOIL, ProtoNet),
episodic task sampling and meta-training / final adaptation.
"""

import copy
from collections import OrderedDict

import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from . import config
from .plotting import plot_meta_loss


class MetaMLP(nn.Module):
    """MLP backbone split into body (feature extractor) + head (classifier),
    with a *functional* forward so gradient-based meta-learners can run the
    inner loop on fast weights without touching the module parameters."""
    def __init__(self, input_size, num_classes, hidden=config.META_HIDDEN):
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

    def __init__(self, input_size, num_classes, algo="MAML", hidden=config.META_HIDDEN):
        super().__init__()
        self.net = MetaMLP(input_size, num_classes, hidden)
        self.algo = algo
        if algo == "Meta-SGD":
            # one learnable learning rate per parameter tensor element
            self.inner_lrs = nn.ParameterDict({
                k.replace(".", "__"): nn.Parameter(torch.full_like(p, config.INNER_LR))
                for k, p in self.net.named_parameters()
            })

    def forward(self, x):
        return self.net(x)

    def _inner_lr(self, key):
        if self.algo == "Meta-SGD":
            return self.inner_lrs[key.replace(".", "__")]
        return config.INNER_LR

    def _frozen(self, key):
        """Which parameters the inner loop must NOT update."""
        if self.algo == "ANIL": return not key.startswith("head")
        if self.algo == "BOIL": return key.startswith("head")
        return False

    def adapted_params(self, xs, ys, steps=config.INNER_STEPS, create_graph=False):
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
    def __init__(self, input_size, num_classes, hidden=config.META_HIDDEN, emb_dim=config.META_HIDDEN):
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


def sample_episode(X_t, y_t, class_idx, rng, k_shot, n_way=config.N_WAY, q_query=config.Q_QUERY):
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
    return (X_t[sup].to(config.DEVICE), y_t[sup].to(config.DEVICE),
            X_t[qry].to(config.DEVICE), y_t[qry].to(config.DEVICE))


def balanced_support(X_t, y_t, class_idx, rng, per_class=config.ADAPT_SHOTS):
    """Balanced support set over ALL classes for the final adaptation."""
    idx = np.concatenate([
        rng.choice(ci, size=min(len(ci), per_class), replace=False)
        for ci in class_idx.values()
    ])
    return X_t[idx].to(config.DEVICE), y_t[idx].to(config.DEVICE)


def train_maml_family(dataset_name, model: GradientMetaLearner, X_t, y_t, class_idx, rng, k_shot,
                      episodes=config.META_EPISODES):
    meta_opt = optim.Adam(model.parameters(), lr=config.META_LR)
    second_order = model.algo in GradientMetaLearner.SECOND_ORDER
    model.train()
    loss_history = []
    model_name = f"{model.algo}_{k_shot}-shot"
    with tqdm(range(episodes), desc=f"{dataset_name}: {model_name} Meta-Training",
              leave=False) as pbar:
        for ep in pbar:
            meta_opt.zero_grad()
            total = 0.0
            for _ in range(config.META_BATCH_TASKS):
                xs, ys, xq, yq = sample_episode(X_t, y_t, class_idx, rng, k_shot)
                fast = model.adapted_params(xs, ys,create_graph=second_order)
                loss = F.cross_entropy(model.net(xq, fast), yq)
                (loss / config.META_BATCH_TASKS).backward()
                total += loss.item()

            meta_opt.step()
            avg_loss = total / config.META_BATCH_TASKS
            loss_history.append(avg_loss)
            pbar.set_postfix(meta_loss=f"{avg_loss:.4f}")

    plot_meta_loss(dataset_name, model_name, loss_history, f"{model_name} Meta-Training Loss")
    return model


def train_reptile(dataset_name, model: GradientMetaLearner, X_t, y_t, class_idx, rng, k_shot,
                  episodes=config.META_EPISODES):
    model.train()
    loss_history = []
    model_name = f"{model.algo}_{k_shot}-shot"
    with tqdm(range(episodes), desc=f"{dataset_name}: {model_name} Meta-Training", leave=False) as pbar:
        for ep in pbar:
            xs, ys, xq, yq = sample_episode(X_t, y_t, class_idx, rng, k_shot)
            x_task = torch.cat([xs, xq])
            y_task = torch.cat([ys, yq])
            fast = copy.deepcopy(model.net)
            opt = optim.SGD(fast.parameters(), lr=config.INNER_LR)
            for _ in range(config.INNER_STEPS):
                opt.zero_grad()
                loss = F.cross_entropy(fast(x_task), y_task)
                loss.backward()
                opt.step()

            with torch.no_grad():
                for p, fp in zip(model.net.parameters(), fast.parameters()):
                    p.add_(config.REPTILE_EPS * (fp - p))
            loss_history.append(loss.item())
            pbar.set_postfix(task_loss=f"{loss.item():.4f}")

    plot_meta_loss(dataset_name, model_name, loss_history, f"{model_name} Meta-Training Loss")
    return model


def train_protonet(dataset_name, model: ProtoNet, X_t, y_t, class_idx, rng, k_shot,
                   episodes=config.META_EPISODES):
    opt = optim.Adam(model.parameters(), lr=config.META_LR)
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
    if config.PROTO_FULL_PROTOTYPES:
        model.eval()
        with torch.no_grad():
            for c, ci in class_idx.items():
                embs = []
                for start in range(0, len(ci), 4096):
                    xb = X_t[ci[start:start + 4096]].to(config.DEVICE)
                    embs.append(model.encoder(xb))
                model.prototypes[c] = torch.cat(embs).mean(0)

    plot_meta_loss(dataset_name, model_name, loss_history, f"{model_name} Meta-Training Loss")
    return model


def train_meta(dataset_name, model, X_train_sc, y_train, k_shot, episodes=config.META_EPISODES,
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
    rng = np.random.default_rng(config.SEED)
    X_t = torch.tensor(X_train_sc, dtype=torch.float32)
    y_t = torch.tensor(np.asarray(y_train), dtype=torch.long)
    class_idx = make_class_index(y_t)
    model.to(config.DEVICE)

    if support is None:
        xs, ys = balanced_support(X_t, y_t, class_idx, np.random.default_rng(config.SEED + 1))
    else:
        xs = torch.tensor(support[0], dtype=torch.float32).to(config.DEVICE)
        ys = torch.tensor(np.asarray(support[1]), dtype=torch.long).to(config.DEVICE)

    if isinstance(model, ProtoNet):
        model = train_protonet(dataset_name, model, X_t, y_t, class_idx, rng, k_shot, episodes)
        if not config.PROTO_FULL_PROTOTYPES:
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
        opt = optim.SGD(model.net.parameters(), lr=config.INNER_LR)
        for _ in range(config.ADAPT_STEPS):
            opt.zero_grad()
            F.cross_entropy(model.net(xs), ys).backward()
            opt.step()
    else:
        # algorithm-consistent adaptation (ANIL: head only, BOIL: body only,
        # Meta-SGD: learned per-parameter LRs), baked into the module weights
        fast = model.adapted_params(xs, ys, steps=config.ADAPT_STEPS, create_graph=False)
        model.bake(fast)
    model.eval()
    return model
