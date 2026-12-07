"""Likelihood models used by TRACE.

All models score a candidate sentence through its word-level text features T_c [n, d];
observed signals of a recording enter only through candidate-independent statistics, so a
whole candidate pool is scored with a few tensor contractions.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, log_expit
from sklearn.covariance import ledoit_wolf_shrinkage
from sklearn.linear_model import LogisticRegression


def _ridge(X: np.ndarray, Y: np.ndarray, lam: float, n_unpen: int = 1) -> np.ndarray:
    """Ridge with the last `n_unpen` columns of X unpenalised (intercepts)."""
    XtX = X.T @ X
    pen = np.full(X.shape[1], lam * len(X) / 1000.0)
    if n_unpen:
        pen[-n_unpen:] = 0.0
    return np.linalg.solve(XtX + np.diag(pen), X.T @ Y)


class GazeModel:
    """p(G | c): Bernoulli fixation + Gaussian log durations for fixated words."""

    def __init__(self, lam: float = 1.0, C: float = 1.0):
        self.lam, self.C = lam, C

    def fit(self, T, subj, fixated, Y):
        """T [N,d] text features; subj [N] int; fixated [N] bool; Y [N,4] log durations."""
        self.n_subj = int(subj.max()) + 1
        S = np.eye(self.n_subj)[subj]
        lr = LogisticRegression(C=self.C, max_iter=2000)
        lr.fit(np.c_[T, S], fixated.astype(int))
        self.w_fix = lr.coef_[0][: T.shape[1]]
        self.b_fix = lr.coef_[0][T.shape[1]:] + lr.intercept_[0]       # per subject
        f = fixated
        X = np.c_[T[f], S[f]]
        beta = _ridge(X, Y[f], self.lam, n_unpen=self.n_subj)
        self.V = beta[: T.shape[1]]                                       # [d,4]
        self.c_subj = beta[T.shape[1]:]                                   # [n_subj,4]
        R = Y[f] - X @ beta
        self.Sigma = np.cov(R.T) + 1e-6 * np.eye(Y.shape[1])
        self.P = np.linalg.inv(self.Sigma)
        return self

    def score(self, TC, subj: int, fixated, Y):
        """TC [K,n,d] candidates; fixated [n]; Y [n,4] (NaN rows for skipped words)."""
        z = TC @ self.w_fix + self.b_fix[subj]                            # [K,n]
        ll = np.where(fixated[None], log_expit(z), log_expit(-z)).sum(1)
        if fixated.any():
            mu = TC[:, fixated] @ self.V + self.c_subj[subj]               # [K,m,4]
            r = Y[fixated][None] - mu
            ll = ll - 0.5 * np.einsum("kmi,ij,kmj->k", r, self.P, r)
        return ll


class ForwardEEG:
    """p(E | G, c): linear-Gaussian forward model y = W t(c) + B n + b + e, e ~ N(0, Sigma).

    Score of candidate c: sum_i t_i(c)' a_i - 0.5 t_i(c)' M t_i(c), with
    a_i = W P (y_i - B n_i - b) and M = W P W'.
    """

    def __init__(self, lam: float = 1.0, n_pcs: int | None = None, use_nuisance: bool = True):
        self.lam, self.n_pcs, self.use_nuisance = lam, n_pcs, use_nuisance

    def fit(self, Y, T, Nz):
        Y = np.asarray(Y, np.float64)
        if self.n_pcs:
            self.y_mean = Y.mean(0)
            _, _, vt = np.linalg.svd(Y[:: max(1, len(Y) // 30000)] - self.y_mean, full_matrices=False)
            self.proj = vt[: self.n_pcs].T                                  # [D,K]
            Y = (Y - self.y_mean) @ self.proj
        else:
            self.proj = None
        if self.use_nuisance:
            self.nz_mu, self.nz_sd = Nz.mean(0), Nz.std(0) + 1e-9
            Nzs = (Nz - self.nz_mu) / self.nz_sd
            X = np.c_[T, Nzs, np.ones(len(T))]
        else:
            X = np.c_[T, np.ones(len(T))]
        beta = _ridge(X, Y, self.lam, n_unpen=1)
        d = T.shape[1]
        self.W = beta[:d]                                                   # [d,D]
        self.B = beta[d:-1]                                                 # [q,D]
        self.b = beta[-1]
        R = Y - X @ beta
        R -= R.mean(0)
        n, D = R.shape
        emp = (R.T @ R) / n
        shrink = ledoit_wolf_shrinkage(R[:: max(1, n // 50000)], assume_centered=True)
        mu = np.trace(emp) / D
        self.shrinkage = float(shrink)
        Sigma = (1 - shrink) * emp + shrink * mu * np.eye(D)
        self.P = np.linalg.inv(Sigma)
        self.G = self.W @ self.P                                            # [d,D]
        self.M = self.G @ self.W.T                                          # [d,d]
        self.r2_text = 1 - (R ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum()
        return self

    def evidence(self, Y, Nz):
        """Candidate-independent per-word statistics a_i [m,d]."""
        Y = np.asarray(Y, np.float64)
        if self.proj is not None:
            Y = (Y - self.y_mean) @ self.proj
        r = Y - self.b
        if self.use_nuisance:
            r = r - ((Nz - self.nz_mu) / self.nz_sd) @ self.B
        return r @ self.G.T

    def score(self, TC, a):
        """TC [K,m,d] candidate features at the observed positions, a [m,d]."""
        lin = np.einsum("kmd,md->k", TC, a)
        quad = np.einsum("kmd,de,kme->k", TC, self.M, TC)
        return lin - 0.5 * quad
