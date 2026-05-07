"""Multivariate time-series generators."""
from __future__ import annotations

from typing import Callable, List, Optional

import numpy as np

from tsdiag.core import Generator, _spawn


def _spectral_radius(M: np.ndarray) -> float:
    """Return spectral radius (largest absolute eigenvalue) of matrix M."""
    eigvals = np.linalg.eigvals(M)
    return float(np.max(np.abs(eigvals)))


class VAR(Generator):
    """Vector AutoRegressive process.

    .. math::

        y_t = \\sum_{i=1}^{p} A_i y_{t-i} + \\varepsilon_t, \\quad
        \\varepsilon_t \\sim \\mathcal{N}(0, \\Sigma)

    Parameters
    ----------
    A_list : list of np.ndarray
        Coefficient matrices, each of shape ``(C, C)``.  Length ``p``.
    sigma : np.ndarray
        Innovation covariance matrix, shape ``(C, C)``.
    burn_in : int
        Number of initial time steps to discard.

    Raises
    ------
    ValueError
        If the companion matrix spectral radius >= 1 (unstable process).
    """

    name = "VAR"

    def __init__(
        self,
        A_list: List[np.ndarray],
        sigma: np.ndarray,
        burn_in: int = 200,
    ):
        self.A_list = [np.asarray(A) for A in A_list]
        self.sigma = np.asarray(sigma)
        self.burn_in = burn_in
        self._C = self.sigma.shape[0]
        self._p = len(self.A_list)

        # Build companion matrix and check stability
        C, p = self._C, self._p
        companion = np.zeros((C * p, C * p))
        for i, A in enumerate(self.A_list):
            companion[:C, i * C: (i + 1) * C] = A
        if p > 1:
            companion[C:, : C * (p - 1)] = np.eye(C * (p - 1))

        sr = _spectral_radius(companion)
        if sr >= 1.0:
            raise ValueError(
                f"VAR is unstable: spectral radius of companion matrix = {sr:.4f} >= 1.0"
            )

        self._chol = np.linalg.cholesky(sigma)

    def sample(self, n: int, T: int, rng: np.random.Generator):
        C, p = self._C, self._p
        total = T + self.burn_in
        rng_n = _spawn(rng, 1)[0]

        noise = rng_n.standard_normal((n, total, C)) @ self._chol.T  # (n, total, C)
        data = np.zeros((n, total + p, C))

        for t in range(p, total + p):
            y_t = noise[:, t - p].copy()
            for i, A in enumerate(self.A_list):
                y_t = y_t + data[:, t - i - 1, :] @ A.T
            data[:, t, :] = y_t

        result = data[:, p + self.burn_in:, :]
        return result, {
            "generator": self.name,
            "params": {
                "A_shapes": [A.shape for A in self.A_list],
                "sigma_shape": self.sigma.shape,
                "burn_in": self.burn_in,
            },
        }


class FactorModel(Generator):
    """Factor model: y_t = B * f_t + eta_t.

    A common factor ``f_t`` (shape ``(n, T, 1)``) is sampled from
    ``factor_gen`` and mapped through loading matrix ``B`` (shape ``(C, 1)``).

    Parameters
    ----------
    factor_gen : Generator
        Generates the common factor.  Must produce ``C=1`` output.
    B : np.ndarray, shape (C, 1) or (C,)
        Loading (mixing) matrix.
    eta_sigma : float
        Standard deviation of idiosyncratic noise.
    """

    name = "FactorModel"

    def __init__(
        self,
        factor_gen: Generator,
        B: np.ndarray,
        eta_sigma: float = 0.1,
    ):
        self.factor_gen = factor_gen
        self.B = np.asarray(B).reshape(-1, 1)  # (C, 1)
        self.eta_sigma = eta_sigma
        self._C = self.B.shape[0]

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rng_f, rng_e = _spawn(rng, 2)
        f, mf = self.factor_gen.sample(n, T, rng_f)  # (n, T, 1)
        eta = rng_e.standard_normal((n, T, self._C)) * self.eta_sigma
        # y_t = B @ f_t + eta_t  →  broadcast: (n, T, C) = f * B.T + eta
        y = f * self.B.T + eta  # (n, T, C)
        return y, {
            "generator": self.name,
            "params": {"eta_sigma": self.eta_sigma, "C": self._C},
            "factor_meta": mf,
        }


class LaggedCoupling(Generator):
    """Lagged dependency: y^(2)_t = link(y^(1)_{t - tau}) + eps_t.

    Useful for testing whether models discover lagged cross-series dependencies.

    Parameters
    ----------
    source : Generator
        Generator for the source channel ``y^(1)``.
    tau : int
        Lag in time steps.
    link : Callable
        Pointwise function applied to the lagged source.
    noise_sigma : float
        Noise added to the target channel.
    """

    name = "LaggedCoupling"

    def __init__(
        self,
        source: Generator,
        tau: int,
        link: Callable = lambda x: x,
        noise_sigma: float = 0.1,
    ):
        self.source = source
        self.tau = tau
        self.link = link
        self.noise_sigma = noise_sigma

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rng_s, rng_e = _spawn(rng, 2)
        # Sample T + tau steps of the source to cover the lag
        x_src, m_src = self.source.sample(n, T + self.tau, rng_s)  # (n, T+tau, 1)
        # y^(1) = x_src[:, tau:, :]  — the "present" values
        y1 = x_src[:, self.tau:, :]  # (n, T, 1)
        # y^(2)_t = link(x_src[:, t, :])  — lagged source
        y2 = self.link(x_src[:, : T, :])  # (n, T, 1)
        noise = rng_e.standard_normal((n, T, 1)) * self.noise_sigma
        y2 = y2 + noise
        y = np.concatenate([y1, y2], axis=2)  # (n, T, 2)
        return y, {
            "generator": self.name,
            "params": {"tau": self.tau, "noise_sigma": self.noise_sigma},
            "source_meta": m_src,
        }


class LinearSCM(Generator):
    """Linear Structural Causal Model with DAG over channels.

    For each node i:  y^(i)_t = sum_{j \\in parents(i)} a_{ij} y^(j)_t + eps^(i)_t

    Parameters
    ----------
    dag : np.ndarray, shape (C, C)
        Adjacency matrix.  ``dag[i, j] = 1`` means i → j (j depends on i).
    weights : np.ndarray, shape (C, C)
        Edge weights (same sparsity pattern as dag).
    noise_sigmas : list of float
        Per-node noise standard deviations, length C.
    """

    name = "LinearSCM"

    def __init__(
        self,
        dag: np.ndarray,
        weights: np.ndarray,
        noise_sigmas: List[float],
    ):
        self.dag = np.asarray(dag)
        self.weights = np.asarray(weights)
        self.noise_sigmas = list(noise_sigmas)
        self._C = self.dag.shape[0]
        self._order = self._topological_sort()

    def _topological_sort(self) -> List[int]:
        """Kahn's algorithm for topological sort of the DAG."""
        C = self._C
        in_degree = self.dag.sum(axis=0).astype(int)  # dag[i,j]=1 means i->j
        queue = [i for i in range(C) if in_degree[i] == 0]
        order = []
        while queue:
            node = queue.pop(0)
            order.append(node)
            for j in range(C):
                if self.dag[node, j]:
                    in_degree[j] -= 1
                    if in_degree[j] == 0:
                        queue.append(j)
        if len(order) != C:
            raise ValueError("DAG contains a cycle.")
        return order

    def sample(self, n: int, T: int, rng: np.random.Generator):
        C = self._C
        rng_e = _spawn(rng, 1)[0]
        # Generate all noise terms first
        noise = np.stack(
            [rng_e.standard_normal((n, T)) * self.noise_sigmas[i] for i in range(C)],
            axis=2,
        )  # (n, T, C)
        y = np.zeros((n, T, C))
        for node in self._order:
            y[:, :, node] = noise[:, :, node]
            for parent in range(C):
                if self.dag[parent, node]:
                    y[:, :, node] += self.weights[parent, node] * y[:, :, parent]
        return y, {
            "generator": self.name,
            "params": {
                "dag_shape": self.dag.shape,
                "noise_sigmas": self.noise_sigmas,
                "topological_order": self._order,
            },
        }
