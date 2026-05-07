"""Trend generators: Linear, Polynomial, Exponential, Piecewise."""
from __future__ import annotations

import numpy as np

from tsdiag.core import Generator


def _sample_param(param, n: int, rng: np.random.Generator) -> np.ndarray:
    """Return an (n, 1, 1) array for *param*.

    If *param* is a tuple ``(lo, hi)``, draw n uniform samples from [lo, hi].
    Otherwise broadcast the scalar value to all n elements.
    """
    if isinstance(param, tuple):
        lo, hi = param
        return rng.uniform(lo, hi, size=(n, 1, 1))
    return np.full((n, 1, 1), param, dtype=float)


class Linear(Generator):
    """f(t) = a + b*t  where t in [0, 1].

    Parameters
    ----------
    a : float or tuple (lo, hi)
        Intercept.  If a tuple, sampled uniformly per batch element.
    b : float or tuple (lo, hi)
        Slope.  If a tuple, sampled uniformly per batch element.
    """

    name = "Linear"

    def __init__(self, a: float | tuple = 0.0, b: float | tuple = 1.0):
        self.a = a
        self.b = b

    def sample(self, n: int, T: int, rng: np.random.Generator):
        t = np.arange(T, dtype=float) / T  # shape (T,)
        a = _sample_param(self.a, n, rng)   # (n, 1, 1)
        b = _sample_param(self.b, n, rng)   # (n, 1, 1)
        # t broadcast to (1, T, 1) then combined with (n, 1, 1) → (n, T, 1)
        data = a + b * t[np.newaxis, :, np.newaxis]
        meta = {
            "generator": self.name,
            "params": {"a": self.a, "b": self.b},
        }
        return data, meta


class Polynomial(Generator):
    """f(t) = sum_k coeffs[k] * t**k   (t in [0, 1]).

    Parameters
    ----------
    coeffs : list of float
        Polynomial coefficients from degree 0 upward.  These are fixed
        (not per-element random), but the design admits arbitrary-degree
        polynomials.
    """

    name = "Polynomial"

    def __init__(self, coeffs: list):
        self.coeffs = list(coeffs)

    def sample(self, n: int, T: int, rng: np.random.Generator):
        t = np.arange(T, dtype=float) / T  # (T,)
        # Build (T,) signal then broadcast to (n, T, 1)
        signal = np.zeros(T, dtype=float)
        for k, c in enumerate(self.coeffs):
            signal = signal + c * (t ** k)
        # Expand: (T,) → (1, T, 1) → (n, T, 1) via broadcast
        data = np.broadcast_to(signal[np.newaxis, :, np.newaxis], (n, T, 1)).copy()
        meta = {
            "generator": self.name,
            "params": {"coeffs": self.coeffs},
        }
        return data, meta


class Exponential(Generator):
    """f(t) = a + b * exp(c * t)  (t in [0, 1]).

    Parameters
    ----------
    a : float or tuple (lo, hi)
        Additive offset.
    b : float or tuple (lo, hi)
        Scale of the exponential.
    c : float or tuple (lo, hi)
        Growth/decay rate.
    """

    name = "Exponential"

    def __init__(self, a: float | tuple = 0.0, b: float | tuple = 1.0, c: float | tuple = 1.0):
        self.a = a
        self.b = b
        self.c = c

    def sample(self, n: int, T: int, rng: np.random.Generator):
        t = np.arange(T, dtype=float) / T  # (T,)
        a = _sample_param(self.a, n, rng)   # (n, 1, 1)
        b = _sample_param(self.b, n, rng)   # (n, 1, 1)
        c = _sample_param(self.c, n, rng)   # (n, 1, 1)
        data = a + b * np.exp(c * t[np.newaxis, :, np.newaxis])
        meta = {
            "generator": self.name,
            "params": {"a": self.a, "b": self.b, "c": self.c},
        }
        return data, meta


class Piecewise(Generator):
    """Piecewise linear trend with K random change-points per series.

    Each series independently draws K change-points uniformly from (0, 1),
    sorts them, and assigns a random slope to each of the K+1 segments drawn
    from *slope_range*.  The signal is continuous: each segment starts at the
    value where the previous one ended.

    Parameters
    ----------
    n_changepoints : int
        Number of interior change-points per series (K).
    slope_range : tuple (lo, hi)
        Slopes are drawn i.i.d. uniformly from this range.
    """

    name = "Piecewise"

    def __init__(self, n_changepoints: int = 3, slope_range: tuple = (-1.0, 1.0)):
        self.n_changepoints = n_changepoints
        self.slope_range = slope_range

    def sample(self, n: int, T: int, rng: np.random.Generator):
        t = np.arange(T, dtype=float) / T   # (T,)
        lo, hi = self.slope_range
        K = self.n_changepoints
        n_segments = K + 1

        data = np.empty((n, T, 1), dtype=float)

        for i in range(n):
            # Draw and sort K change-points in (0, 1)
            cps = np.sort(rng.uniform(0.0, 1.0, size=K))
            # Boundaries: 0, cp1, cp2, ..., cpK, 1
            boundaries = np.concatenate([[0.0], cps, [1.0]])
            # Draw one slope per segment
            slopes = rng.uniform(lo, hi, size=n_segments)

            series = np.empty(T, dtype=float)
            current_val = 0.0
            for seg in range(n_segments):
                seg_start = boundaries[seg]
                seg_end = boundaries[seg + 1]
                # Mask for time indices falling in this segment
                if seg < n_segments - 1:
                    mask = (t >= seg_start) & (t < seg_end)
                else:
                    # Include the right endpoint in the final segment
                    mask = (t >= seg_start) & (t <= seg_end)
                seg_t = t[mask]
                series[mask] = current_val + slopes[seg] * (seg_t - seg_start)
                if mask.any():
                    current_val = series[mask][-1]
            data[i, :, 0] = series

        meta = {
            "generator": self.name,
            "params": {
                "n_changepoints": self.n_changepoints,
                "slope_range": self.slope_range,
            },
        }
        return data, meta


class Logarithmic(Generator):
    """f(t) = a * log_b(t + 1)  (t in [0, T-1]).

    Parameters
    ----------
    a : float or tuple (lo, hi)
        Scale factor.
    base : float or tuple (lo, hi)
        Logarithm base.
    """

    name = "Logarithmic"

    def __init__(self, a: float | tuple = 1.0, base: float | tuple = 2.0):
        self.a = a
        self.base = base

    def sample(self, n: int, T: int, rng: np.random.Generator):
        t = np.arange(1, T + 1, dtype=float)  # avoid log(0)
        a = _sample_param(self.a, n, rng)       # (n, 1, 1)
        b = _sample_param(self.base, n, rng)    # (n, 1, 1)
        # log_b(t) = ln(t) / ln(b)
        data = a * (np.log(t[np.newaxis, :, np.newaxis]) / np.log(b))
        meta = {
            "generator": self.name,
            "params": {"a": self.a, "base": self.base},
        }
        return data, meta


class Logistic(Generator):
    """f(t) = L / (1 + exp(-k * (t - t0)))   (logistic/sigmoid curve).

    Parameters
    ----------
    L : float or tuple (lo, hi)
        Carrying capacity (max value).
    k : float or tuple (lo, hi)
        Growth rate.
    t0_frac : float or tuple (lo, hi)
        Midpoint as fraction of T (0 to 1).
    """

    name = "Logistic"

    def __init__(self, L: float | tuple = 1.0, k: float | tuple = (5.0, 15.0), t0_frac: float | tuple = 0.5):
        self.L = L
        self.k = k
        self.t0_frac = t0_frac

    def sample(self, n: int, T: int, rng: np.random.Generator):
        t = np.arange(T, dtype=float) / T  # normalized [0, 1)
        L = _sample_param(self.L, n, rng)         # (n, 1, 1)
        k = _sample_param(self.k, n, rng)         # (n, 1, 1)
        t0 = _sample_param(self.t0_frac, n, rng)  # (n, 1, 1)
        data = L / (1.0 + np.exp(-k * (t[np.newaxis, :, np.newaxis] - t0)))
        meta = {
            "generator": self.name,
            "params": {"L": self.L, "k": self.k, "t0_frac": self.t0_frac},
        }
        return data, meta


class Gompertz(Generator):
    """f(t) = a * exp(-b * exp(-k * t))   (Gompertz growth curve).

    Parameters
    ----------
    a : float or tuple (lo, hi)
        Asymptotic value.
    b : float or tuple (lo, hi)
        Displacement along t.
    k : float or tuple (lo, hi)
        Growth rate.
    """

    name = "Gompertz"

    def __init__(self, a: float | tuple = 1.0, b: float | tuple = (1.0, 5.0), k: float | tuple = (3.0, 10.0)):
        self.a = a
        self.b = b
        self.k = k

    def sample(self, n: int, T: int, rng: np.random.Generator):
        t = np.arange(T, dtype=float) / T  # [0, 1)
        a = _sample_param(self.a, n, rng)
        b = _sample_param(self.b, n, rng)
        k = _sample_param(self.k, n, rng)
        data = a * np.exp(-b * np.exp(-k * t[np.newaxis, :, np.newaxis]))
        meta = {
            "generator": self.name,
            "params": {"a": self.a, "b": self.b, "k": self.k},
        }
        return data, meta


class PowerLaw(Generator):
    """f(t) = a * (t + 1)^b   (power law growth/decay).

    Parameters
    ----------
    a : float or tuple (lo, hi)
        Scale factor.
    b : float or tuple (lo, hi)
        Exponent (b > 0 grows, b < 0 decays).
    """

    name = "PowerLaw"

    def __init__(self, a: float | tuple = 1.0, b: float | tuple = 0.5):
        self.a = a
        self.b = b

    def sample(self, n: int, T: int, rng: np.random.Generator):
        t = np.arange(1, T + 1, dtype=float)  # [1, T]
        a = _sample_param(self.a, n, rng)
        b = _sample_param(self.b, n, rng)
        data = a * (t[np.newaxis, :, np.newaxis] ** b)
        meta = {
            "generator": self.name,
            "params": {"a": self.a, "b": self.b},
        }
        return data, meta


class Step(Generator):
    """Step function: f(t) = c for t < t0, f(t) = d for t >= t0.

    Parameters
    ----------
    c : float or tuple (lo, hi)
        Value before step.
    d : float or tuple (lo, hi)
        Value after step.
    t0_frac : float or tuple (lo, hi)
        Step position as fraction of T.
    """

    name = "Step"

    def __init__(self, c: float | tuple = 0.0, d: float | tuple = 1.0, t0_frac: float | tuple = 0.5):
        self.c = c
        self.d = d
        self.t0_frac = t0_frac

    def sample(self, n: int, T: int, rng: np.random.Generator):
        t = np.arange(T, dtype=float) / T
        c = _sample_param(self.c, n, rng)         # (n, 1, 1)
        d = _sample_param(self.d, n, rng)         # (n, 1, 1)
        t0 = _sample_param(self.t0_frac, n, rng)  # (n, 1, 1)
        t_expanded = t[np.newaxis, :, np.newaxis]  # (1, T, 1)
        data = np.where(t_expanded < t0, c, d)
        meta = {
            "generator": self.name,
            "params": {"c": self.c, "d": self.d, "t0_frac": self.t0_frac},
        }
        return data, meta


class GaussianBell(Generator):
    """Gaussian bell curve: f(t) = a * exp(-(t - t0)^2 / (2*sigma^2)).

    Parameters
    ----------
    a : float or tuple (lo, hi)
        Amplitude.
    t0_frac : float or tuple (lo, hi)
        Center position as fraction of T.
    sigma_frac : float or tuple (lo, hi)
        Width (std) as fraction of T.
    """

    name = "GaussianBell"

    def __init__(self, a: float | tuple = 1.0, t0_frac: float | tuple = 0.5, sigma_frac: float | tuple = 0.1):
        self.a = a
        self.t0_frac = t0_frac
        self.sigma_frac = sigma_frac

    def sample(self, n: int, T: int, rng: np.random.Generator):
        t = np.arange(T, dtype=float) / T
        a = _sample_param(self.a, n, rng)
        t0 = _sample_param(self.t0_frac, n, rng)
        sigma = _sample_param(self.sigma_frac, n, rng)
        t_expanded = t[np.newaxis, :, np.newaxis]
        data = a * np.exp(-((t_expanded - t0) ** 2) / (2 * sigma ** 2))
        meta = {
            "generator": self.name,
            "params": {"a": self.a, "t0_frac": self.t0_frac, "sigma_frac": self.sigma_frac},
        }
        return data, meta
