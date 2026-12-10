"""AUC, a small logistic regression (for the baseline the plan quotes) and leave-one-clip-out folds. numpy only."""
import numpy as np


def auc(pos, neg):
    """P(a positive scores above a negative), ties half"""
    p, n = np.asarray(pos, float), np.asarray(neg, float)
    p, n = p[~np.isnan(p)], n[~np.isnan(n)]
    if not len(p) or not len(n):
        return float('nan')
    return float(((p[:, None] > n[None]).sum() + .5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n)))


def logistic(X, y, C=1.0, iters=50):
    """L2 logistic regression (penalty |w|^2 / 2C, intercept free), Newton steps; X standardised by the caller"""
    X1 = np.c_[np.ones(len(X)), X]
    w = np.zeros(X1.shape[1])
    R = np.eye(len(w)) / C
    R[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X1 @ w))
        g = X1.T @ (p - y) + R @ w
        H = X1.T @ (X1 * (p * (1 - p))[:, None]) + R
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return w


def loco_logistic(X, y, groups, train_mask=None):
    """leave-one-clip-out decision values of a logistic on standardised X (y: 1 = the good class)"""
    X = np.asarray(X, float)
    s = np.full(len(X), np.nan)
    tm = np.ones(len(X), bool) if train_mask is None else train_mask
    for g in np.unique(groups):
        tr, te = (groups != g) & tm, groups == g
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        w = logistic((X[tr] - mu) / sd, y[tr].astype(float))
        s[te] = np.c_[np.ones(te.sum()), (X[te] - mu) / sd] @ w
    return s
