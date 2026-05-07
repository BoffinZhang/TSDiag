"""Gaussian-process generators with composable kernels."""
from __future__ import annotations

import functools
from typing import Callable

import numpy as np
from scipy.special import kv, gamma

from tsdiag.core import Generator, _spawn


# ---------------------------------------------------------------------------
# Kernel functions
# ---------------------------------------------------------------------------

def rbf_kernel(t: np.ndarray, length_scale: float, variance: float = 1.0) -> np.ndarray:
    """RBF/Squared-Exponential kernel: K(i,j) = variance * exp(-0.5 * (t_i - t_j)^2 / length_scale^2)."""
    r2 = (t[:, None] - t[None, :]) ** 2
    return variance * np.exp(-0.5 * r2 / length_scale ** 2)


def matern_kernel(
    t: np.ndarray, length_scale: float, nu: float, variance: float = 1.0
) -> np.ndarray:
    """Matérn kernel. Uses scipy.special.kv for the modified Bessel function.

    Special-cases nu = 0.5, 1.5, 2.5 for efficiency; falls back to the general
    formula using kv for other values of nu.
    """
    r = np.abs(t[:, None] - t[None, :])
    l = length_scale

    if np.isclose(nu, 0.5):
        K = variance * np.exp(-r / l)
    elif np.isclose(nu, 1.5):
        s = np.sqrt(3.0) * r / l
        K = variance * (1.0 + s) * np.exp(-s)
    elif np.isclose(nu, 2.5):
        s = np.sqrt(5.0) * r / l
        K = variance * (1.0 + s + s ** 2 / 3.0) * np.exp(-s)
    else:
        # General Matern via modified Bessel function of second kind
        # K(i,j) = variance * 2^(1-nu)/Gamma(nu) * (sqrt(2*nu)*r/l)^nu * kv(nu, sqrt(2*nu)*r/l)
        # Handle r == 0 separately (kv(nu, 0) is inf)
        s = np.sqrt(2.0 * nu) * r / l
        with np.errstate(divide="ignore", invalid="ignore"):
            kv_val = kv(nu, s)
        prefactor = (2.0 ** (1.0 - nu)) / gamma(nu)
        K_raw = variance * prefactor * (s ** nu) * kv_val
        # On the diagonal r==0 => s==0 => K should equal variance
        diag_mask = r == 0.0
        K_raw = np.where(diag_mask, variance, K_raw)
        K = K_raw

    return K


def periodic_kernel(
    t: np.ndarray, length_scale: float, period: float, variance: float = 1.0
) -> np.ndarray:
    """Periodic kernel: K(i,j) = variance * exp(-2 * sin^2(pi*|t_i-t_j|/period) / length_scale^2)."""
    r = np.abs(t[:, None] - t[None, :])
    sin2 = np.sin(np.pi * r / period) ** 2
    return variance * np.exp(-2.0 * sin2 / length_scale ** 2)


def linear_kernel(t: np.ndarray, variance: float = 1.0, c: float = 0.0) -> np.ndarray:
    """Linear kernel: K(i,j) = variance * (t_i - c) * (t_j - c)."""
    tc = t - c
    return variance * tc[:, None] * tc[None, :]


def white_kernel(t: np.ndarray, variance: float = 1.0) -> np.ndarray:
    """White noise kernel: K(i,j) = variance * delta(i,j)."""
    return variance * np.eye(len(t))


# ---------------------------------------------------------------------------
# Kernel bank
# ---------------------------------------------------------------------------

KERNEL_BANK: list[Callable] = [
    functools.partial(rbf_kernel, length_scale=0.1),
    functools.partial(rbf_kernel, length_scale=0.3),
    functools.partial(matern_kernel, length_scale=0.1, nu=1.5),
    functools.partial(matern_kernel, length_scale=0.3, nu=2.5),
    functools.partial(periodic_kernel, length_scale=0.5, period=0.1),
    functools.partial(periodic_kernel, length_scale=0.5, period=0.25),
    functools.partial(linear_kernel, variance=1.0),
    functools.partial(white_kernel, variance=0.1),
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _cholesky_sample(
    K: np.ndarray,
    n: int,
    rng: np.random.Generator,
    jitter: float = 1e-6,
    max_retries: int = 3,
) -> np.ndarray:
    """Draw *n* samples from N(0, K) via Cholesky decomposition.

    Retries with increasing jitter on LinAlgError.

    Returns
    -------
    np.ndarray of shape (n, T)
    """
    T = K.shape[0]
    for attempt in range(max_retries):
        try:
            L = np.linalg.cholesky(K + jitter * np.eye(T))
            z = rng.standard_normal((T, n))
            return (L @ z).T  # shape (n, T)
        except np.linalg.LinAlgError:
            jitter *= 10
    raise np.linalg.LinAlgError("Cholesky failed after retries")


# ---------------------------------------------------------------------------
# GPGenerator
# ---------------------------------------------------------------------------

class GPGenerator(Generator):
    """Sample from a GP prior with a given kernel factory.

    Parameters
    ----------
    kernel_factory : callable
        f(t) -> (T, T) covariance matrix.
    jitter : float
        Added to diagonal for numerical stability.
    """

    name = "GPGenerator"

    def __init__(self, kernel_factory: Callable, jitter: float = 1e-6):
        self.kernel_factory = kernel_factory
        self.jitter = jitter

    def sample(self, n: int, T: int, rng: np.random.Generator) -> tuple:
        if T > 2048:
            raise ValueError(f"T={T} exceeds maximum allowed length of 2048.")
        t = np.linspace(0.0, 1.0, T)
        K = self.kernel_factory(t)
        samples = _cholesky_sample(K, n, rng, jitter=self.jitter)  # (n, T)
        data = samples[:, :, np.newaxis]  # (n, T, 1)
        meta = {
            "generator": self.name,
            "params": {
                "kernel_factory": repr(self.kernel_factory),
                "jitter": self.jitter,
            },
        }
        return data, meta

    def bayes_optimum(self) -> Callable:
        """Return Kriging predictor: f(context, horizon) -> forecast.

        Given context of shape (n, t_ctx, 1) and scalar horizon H, predicts
        the next H steps using the GP posterior mean (Kriging mean).

        The total series length is inferred as T = t_ctx + horizon and the
        kernel is evaluated on t = linspace(0, 1, T).
        """
        kernel_factory = self.kernel_factory
        jitter = self.jitter

        def predictor(context: np.ndarray, horizon: int) -> np.ndarray:
            n, t_ctx, _ = context.shape
            T = t_ctx + horizon
            t = np.linspace(0.0, 1.0, T)
            K_full = kernel_factory(t)  # (T, T)
            K_cc = K_full[:t_ctx, :t_ctx]  # (t_ctx, t_ctx)
            K_sc = K_full[t_ctx:, :t_ctx]  # (horizon, t_ctx)
            # Solve K_cc @ alpha = context[i, :, 0]  for each series
            A = K_cc + jitter * np.eye(t_ctx)
            # context[:, :, 0] shape (n, t_ctx); transpose to (t_ctx, n) for solve
            alpha = np.linalg.solve(A, context[:, :, 0].T)  # (t_ctx, n)
            forecast = K_sc @ alpha  # (horizon, n)
            return forecast.T[:, :, np.newaxis]  # (n, horizon, 1)

        return predictor


# ---------------------------------------------------------------------------
# KernelSynth
# ---------------------------------------------------------------------------

class KernelSynth(Generator):
    """Randomly compose kernels from KERNEL_BANK using binary ops (+, *).

    Parameters
    ----------
    max_kernels : int
        Maximum number of base kernels to combine.
    jitter : float
    """

    name = "KernelSynth"

    def __init__(self, max_kernels: int = 5, jitter: float = 1e-6):
        self.max_kernels = max_kernels
        self.jitter = jitter

    def sample(self, n: int, T: int, rng: np.random.Generator) -> tuple:
        if T > 2048:
            raise ValueError(f"T={T} exceeds maximum allowed length of 2048.")

        k = int(rng.integers(1, self.max_kernels + 1))
        indices = rng.integers(0, len(KERNEL_BANK), size=k)
        chosen = [KERNEL_BANK[i] for i in indices]
        chosen_names = [
            getattr(fn, "func", fn).__name__ + str(dict(getattr(fn, "keywords", {})))
            for fn in chosen
        ]

        t = np.linspace(0.0, 1.0, T)

        # Build combined kernel and description string
        K, description = self._compose(chosen, chosen_names, t, rng)

        samples = _cholesky_sample(K, n, rng, jitter=self.jitter)  # (n, T)
        data = samples[:, :, np.newaxis]  # (n, T, 1)
        meta = {
            "generator": self.name,
            "params": {
                "max_kernels": self.max_kernels,
                "jitter": self.jitter,
            },
            "kernel_description": description,
        }
        return data, meta

    @staticmethod
    def _compose(
        kernels: list[Callable],
        names: list[str],
        t: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, str]:
        """Combine a list of kernel callables with random binary + / * ops."""
        if len(kernels) == 1:
            return kernels[0](t), names[0]

        K = kernels[0](t)
        desc = names[0]
        for kf, nm in zip(kernels[1:], names[1:]):
            op = rng.integers(0, 2)  # 0 => add, 1 => multiply
            K_next = kf(t)
            if op == 0:
                K = K + K_next
                desc = f"({desc} + {nm})"
            else:
                K = K * K_next
                desc = f"({desc} * {nm})"
        return K, desc
