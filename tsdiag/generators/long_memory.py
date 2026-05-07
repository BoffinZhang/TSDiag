"""Long-memory generators: Fractional Brownian Motion and ARFIMA."""
from __future__ import annotations

import numpy as np
from scipy.special import gamma, gammaln

from tsdiag.core import Generator, _spawn


def _sample_param(param, n: int, rng: np.random.Generator) -> np.ndarray:
    """Return shape (n,) array.

    If *param* is a two-element tuple ``(lo, hi)``, sample uniformly from
    ``[lo, hi)``.  Otherwise broadcast the scalar value.
    """
    if isinstance(param, (tuple, list)) and len(param) == 2:
        lo, hi = float(param[0]), float(param[1])
        return rng.uniform(lo, hi, size=n)
    return np.full(n, float(param))


# ---------------------------------------------------------------------------
# Davies-Harte helper
# ---------------------------------------------------------------------------

def _davies_harte_fbm(H: float, T: int, rng: np.random.Generator) -> np.ndarray:
    """Davies-Harte fBm sample of length T.

    Generates fGn (stationary increments) via the circulant-embedding /
    Davies-Harte FFT method in O(T log T), then integrates to obtain fBm.

    Parameters
    ----------
    H : float
        Hurst exponent in (0, 1).
    T : int
        Number of output time steps.
    rng : np.random.Generator
        Seeded random-number generator.

    Returns
    -------
    np.ndarray of shape (T,)
        Fractional Brownian Motion path starting at 0.
    """
    n = T
    # fGn autocovariance at lags 0..n
    k = np.arange(n + 1, dtype=float)
    gamma_k = 0.5 * (np.abs(k - 1) ** (2 * H) - 2.0 * k ** (2 * H) + (k + 1) ** (2 * H))

    # Circulant embedding of size 2n
    m = 2 * n
    row = np.empty(m)
    row[: n + 1] = gamma_k
    row[n + 1 :] = gamma_k[-2:0:-1]  # mirror: indices n-1 down to 1

    # Eigenvalues of the circulant (must be non-negative for the method to work)
    lam = np.fft.fft(row).real / m
    lam = np.maximum(lam, 0.0)  # clip tiny numerical negatives

    # Sample fGn in the frequency domain
    rr = rng.standard_normal(m)
    ri = rng.standard_normal(m)
    W = (rr + 1j * ri) / np.sqrt(2.0)
    # Enforce real-valued output by fixing DC and Nyquist components
    W[0] = rng.standard_normal() / np.sqrt(2.0) * np.sqrt(2.0)
    if m % 2 == 0:
        W[m // 2] = rng.standard_normal() / np.sqrt(2.0) * np.sqrt(2.0)

    # Multiply by sqrt(eigenvalues * m) in frequency domain, then iFFT
    Z = np.fft.ifft(np.sqrt(lam * m) * W).real[:n]

    # Z is stationary fGn; cumulative sum gives fBm (non-stationary)
    return np.cumsum(Z)


# ---------------------------------------------------------------------------
# ARFIMA fractional-differencing helper
# ---------------------------------------------------------------------------

def _arfima_weights(d: float, T: int) -> np.ndarray:
    """Fractional integration weights pi_k for k = 0 .. T-1.

    The MA(inf) representation of Delta^{-d} has coefficients:

        pi_k = Gamma(k + d) / (Gamma(k + 1) * Gamma(d))

    Computed in log-space for numerical stability and normalised so the
    maximum absolute weight is 1.

    Parameters
    ----------
    d : float
        Fractional differencing parameter.  Values in (0, 0.5) give
        long-memory stationary processes.
    T : int
        Number of weights (truncation length).

    Returns
    -------
    np.ndarray of shape (T,)
    """
    k = np.arange(T, dtype=float)
    log_weights = gammaln(k + d) - gammaln(k + 1.0) - gammaln(d)
    weights = np.exp(log_weights)
    return weights


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------

class FractionalBrownianMotion(Generator):
    """Fractional Brownian Motion via the Davies-Harte (FFT) method.

    Complexity is O(T log T) — Cholesky is NOT used.

    Parameters
    ----------
    hurst : float | tuple
        Hurst exponent in (0, 1).  ``H = 0.5`` recovers standard BM.
        If a two-element tuple ``(lo, hi)`` is supplied, each series in a
        batch draws its own H uniformly from ``[lo, hi)``.
    """

    name = "FractionalBrownianMotion"

    def __init__(self, hurst: float | tuple = 0.7):
        self.hurst = hurst

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rng_p, rng_s = _spawn(rng, 2)

        hursts = _sample_param(self.hurst, n, rng_p)

        data = np.empty((n, T, 1), dtype=np.float64)
        child_rngs = _spawn(rng_s, n)
        for i in range(n):
            data[i, :, 0] = _davies_harte_fbm(float(hursts[i]), T, child_rngs[i])

        return data, {
            "generator": self.name,
            "params": {"hurst": self.hurst},
        }


class ARFIMA(Generator):
    """ARFIMA(p=0, d, q=0) process via fractional differencing.

    Generates ``x_t = Delta^{-d} eps_t`` by convolving white noise with the
    truncated MA(inf) fractional integration weights.

    Parameters
    ----------
    p : int
        AR order.  Kept at 0 in this implementation.
    d : float | tuple
        Fractional differencing parameter in ``(-0.5, 0.5)`` for
        stationarity.  If a tuple ``(lo, hi)``, each series samples its
        own d uniformly from ``[lo, hi)``.
    q : int
        MA order.  Kept at 0 in this implementation.
    sigma : float
        Innovation standard deviation.
    """

    name = "ARFIMA"

    def __init__(
        self,
        p: int = 0,
        d: float | tuple = 0.3,
        q: int = 0,
        sigma: float = 1.0,
    ):
        self.p = int(p)
        self.d = d
        self.q = int(q)
        self.sigma = float(sigma)

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rng_p, rng_s = _spawn(rng, 2)

        ds = _sample_param(self.d, n, rng_p)

        data = np.empty((n, T, 1), dtype=np.float64)
        child_rngs = _spawn(rng_s, n)
        for i in range(n):
            d_i = float(ds[i])
            # White noise innovations
            eps = child_rngs[i].standard_normal(T) * self.sigma
            # Fractional integration weights (truncated to T terms)
            weights = _arfima_weights(d_i, T)
            # Convolve: full convolution, keep first T points
            series = np.convolve(eps, weights, mode="full")[:T]
            data[i, :, 0] = series

        return data, {
            "generator": self.name,
            "params": {
                "p": self.p,
                "d": self.d,
                "q": self.q,
                "sigma": self.sigma,
            },
        }
