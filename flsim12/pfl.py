"""Personalized client updates for APFL, Ditto, FedRep and pFedMe.

APFL (Deng et al., 2020) learns a blend of shared and local weights.
Ditto (Li et al., 2021) penalizes distance from the shared model.
FedRep (Collins et al., 2021) keeps a local head and shares the LSTM.
pFedMe (Dinh et al., 2020) uses inner proximal steps for each minibatch.

These variants use the same Adam settings and minibatch order as FedAvg.
The APFL mixing weight uses projected SGD on [0, 1]. Optimizer state is
reset each round. The parameter helpers accept NumPy arrays and tensors.
"""
import numpy as np


def p_add(a, b, s=1.0):
    return {k: a[k] + s * b[k] for k in a}


def p_sub(a, b):
    return {k: a[k] - b[k] for k in a}


def p_scale(a, s):
    return {k: s * a[k] for k in a}


def p_mix(a, b, w):
    """w·a + (1-w)·b"""
    return {k: w * a[k] + (1.0 - w) * b[k] for k in a}


def p_dot(a, b):
    return float(sum(float((a[k] * b[k]).sum()) for k in a))


class Adam:
    """Apply Adam with PyTorch defaults, optionally updating only the specified keys."""

    def __init__(self, lr, keys=None):
        self.lr, self.keys = float(lr), keys
        self.m = self.v = None
        self.t = 0

    def step(self, params, grads):
        keys = list(self.keys) if self.keys is not None else list(params)
        if self.m is None:
            self.m = {k: grads[k] * 0.0 for k in keys}
            self.v = {k: grads[k] * 0.0 for k in keys}
        self.t += 1
        bc1, bc2 = 1.0 - 0.9 ** self.t, 1.0 - 0.999 ** self.t
        out = dict(params)
        for k in keys:
            g = grads[k]
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * (g * g)
            out[k] = params[k] - self.lr * (self.m[k] / bc1) / ((self.v[k] / bc2) ** 0.5 + 1e-8)
        return out


def batches(n, batch_size, seed):
    perm = np.random.RandomState(seed).permutation(n)
    return [perm[s:s + batch_size] for s in range(0, n, batch_size)]


# ---------------------------------------------------------------------------
# One client update
# ---------------------------------------------------------------------------
def fedavg_client(be, w, X, y, hp, seeds):
    """Train one client from the current group model."""
    opt = Adam(hp["lr"])
    for sd in seeds:
        for idx in batches(len(X), hp["batch"], sd):
            _, g = be.loss_grad(w, X[idx], y[idx])
            w = opt.step(w, g)
    return w


def apfl_client(be, w, v, alpha, X, y, hp, seeds):
    opt_w, opt_v = Adam(hp["lr"]), Adam(hp["lr"])
    for sd in seeds:
        for idx in batches(len(X), hp["batch"], sd):
            Xb, yb = X[idx], y[idx]
            _, gw = be.loss_grad(w, Xb, yb)
            _, gb = be.loss_grad(p_mix(v, w, alpha), Xb, yb)  # Evaluate the mixture before updating either model or alpha.
            g_alpha = p_dot(p_sub(v, w), gb)
            w_next = opt_w.step(w, gw)
            v = opt_v.step(v, p_scale(gb, alpha))
            if hp["alpha_lr"] > 0:
                alpha = float(min(1.0, max(0.0, alpha - hp["alpha_lr"] * g_alpha)))
            w = w_next
    return w, v, alpha


def ditto_client(be, w_global, v, X, y, hp, seeds_w, seeds_v):
    w = fedavg_client(be, w_global, X, y, hp, seeds_w)
    opt = Adam(hp["lr"])
    for sd in seeds_v:
        for idx in batches(len(X), hp["batch"], sd):
            _, g = be.loss_grad(v, X[idx], y[idx])
            v = opt.step(v, p_add(g, p_sub(v, w_global), hp["lam"]))
    return w, v


def fedrep_client(be, w_global, head, X, y, hp, seeds_head, seeds_body):
    hk = list(be.head_keys)
    bk = [k for k in w_global if k not in hk]
    params = {k: (head[k] if k in hk else w_global[k]) for k in w_global}
    opt_h = Adam(hp["lr"], keys=hk)
    for sd in seeds_head:  # Freeze the representation while fitting the head.
        for idx in batches(len(X), hp["batch"], sd):
            _, g = be.loss_grad(params, X[idx], y[idx])
            params = opt_h.step(params, g)
    opt_b = Adam(hp["lr"], keys=bk)
    for sd in seeds_body:  # Freeze the head while fitting the representation.
        for idx in batches(len(X), hp["batch"], sd):
            _, g = be.loss_grad(params, X[idx], y[idx])
            params = opt_b.step(params, g)
    return params, {k: params[k] for k in hk}


def pfedme_client(be, w_global, X, y, hp, seeds):
    w, theta = w_global, w_global  # Restart inner optimization from the current global model.
    opt_t, opt_w = Adam(hp["lr"]), Adam(hp["lr"])
    for sd in seeds:
        for idx in batches(len(X), hp["batch"], sd):
            Xb, yb = X[idx], y[idx]
            for _ in range(int(hp["inner_steps"])):
                _, g = be.loss_grad(theta, Xb, yb)
                theta = opt_t.step(theta, p_add(g, p_sub(theta, w), hp["lam"]))
            w = opt_w.step(w, p_scale(p_sub(w, theta), hp["lam"]))
    return w, theta


# ---------------------------------------------------------------------------
# Per-client prediction and initialization
# ---------------------------------------------------------------------------
def personal_params(algo, w, pers, be):
    """Assemble the prediction weights for each cell."""
    if algo == "apfl":
        return [p_mix(v, w, a) for v, a in pers]
    if algo == "fedrep":
        hk = set(be.head_keys)
        return [{k: (h[k] if k in hk else w[k]) for k in w} for h in pers]
    return list(pers)  # ditto: v, pfedme: θ


def init_personal(algo, w0, K, hp, be):
    if algo == "apfl":
        return [(w0, float(hp["alpha0"])) for _ in range(K)]
    if algo == "fedrep":
        return [{k: w0[k] for k in be.head_keys} for _ in range(K)]
    return [w0 for _ in range(K)]
