"""Statistics for Study 2: Firth logistic regression, added-information test, bootstrap, Holm."""

from typing import Dict, List, Sequence

import numpy as np
from scipy.special import expit
from scipy.stats import chi2, norm
from sklearn.metrics import roc_auc_score


def logit(p: np.ndarray) -> np.ndarray:
    """Log-odds, clipped away from 0 and 1."""
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def firth(X: np.ndarray, y: np.ndarray, iters: int = 100,
          *, fix_last: bool = False) -> Dict[str, np.ndarray]:
    """Maximize the full-design Firth likelihood, optionally fixing the last coefficient at zero."""
    beta = np.zeros(X.shape[1])
    free = slice(None, -1) if fix_last else slice(None)
    for _ in range(iters):
        p = expit(X @ beta)
        w = p * (1 - p)
        info = X.T @ (X * w[:, None])
        xw = X * np.sqrt(w)[:, None]
        h = np.einsum("ij,ji->i", xw, np.linalg.solve(info, xw.T))
        score = X.T @ (y - p + h * (0.5 - p))
        step = np.linalg.solve(info[free, free], score[free])
        beta[free] += step
        if np.max(np.abs(X[:, free] @ step)) < 1e-8:
            break
    lp = X @ beta
    p = expit(lp)
    info = X.T @ (X * (p * (1 - p))[:, None])
    ll = float(np.sum(y * lp - np.logaddexp(0, lp)) + 0.5 * np.linalg.slogdet(info)[1])
    return {"beta": beta, "se": np.sqrt(np.diag(np.linalg.inv(info))), "ll": ll, "lp": lp}


def added_information(y: np.ndarray, p_a: np.ndarray, x: np.ndarray) -> Dict[str, float]:
    """Test the readout coefficient with a nested Firth likelihood-ratio test (1 df)."""
    y = np.asarray(y, dtype=float)
    base_X = np.column_stack([np.ones(len(y)), logit(p_a)])
    base = firth(base_X, y)
    centered = np.asarray(x, dtype=float) - np.mean(x)
    scale = np.std(centered)
    if np.ptp(x) == 0:
        return {"coef": 0.0, "se": float("nan"), "lr": 0.0, "p": 1.0, "lp_full": base["lp"], "lp_base": base["lp"]}
    design = np.column_stack([base_X, centered / scale])
    if np.linalg.matrix_rank(design) < design.shape[1]:
        return {"coef": 0.0, "se": float("nan"), "lr": 0.0, "p": 1.0, "lp_full": base["lp"], "lp_base": base["lp"]}
    full = firth(design, y)
    # Both likelihoods use the same full-design information determinant.
    null = firth(design, y, fix_last=True)
    lr = max(0.0, 2 * (full["ll"] - null["ll"]))
    return {"coef": float(full["beta"][2] / scale), "se": float(full["se"][2] / scale), "lr": lr,
            "p": float(chi2.sf(lr, 1)), "lp_full": full["lp"], "lp_base": base["lp"]}


def auroc_ci(y: np.ndarray, s: np.ndarray, n_boot: int, seed: int, level: float = 0.95) -> Dict[str, object]:
    """AUROC with a percentile bootstrap interval."""
    rng = np.random.default_rng(seed)
    n, b = len(y), []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() != y[i].max():
            b.append(roc_auc_score(y[i], s[i]))
    q = [(1 - level) / 2 * 100, (1 + level) / 2 * 100]
    return {"auroc": round(float(roc_auc_score(y, s)), 4), "ci": np.percentile(b, q).round(4).tolist()}


def paired_auroc_diff(y: np.ndarray, a: np.ndarray, b: np.ndarray, n_boot: int, seed: int,
                      level: float = 0.95) -> Dict[str, object]:
    """AUROC(a) - AUROC(b) on the same cases, percentile bootstrap interval."""
    rng = np.random.default_rng(seed)
    n, d = len(y), []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() != y[i].max():
            d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    q = [(1 - level) / 2 * 100, (1 + level) / 2 * 100]
    return {"diff": round(float(roc_auc_score(y, a) - roc_auc_score(y, b)), 4),
            "ci": np.percentile(d, q).round(4).tolist()}


def holm(pvals: Sequence[float], alpha: float) -> List[bool]:
    """Holm step-down rejections, in the input order."""
    order = np.argsort(pvals)
    m, reject = len(pvals), [False] * len(pvals)
    for rank, idx in enumerate(order):
        if pvals[idx] > alpha / (m - rank):
            break
        reject[idx] = True
    return reject


def wald_ci(coef: float, se: float, level: float = 0.95) -> List[float]:
    """Wald interval for a coefficient."""
    z = norm.ppf((1 + level) / 2)
    return [round(coef - z * se, 4), round(coef + z * se, 4)]
