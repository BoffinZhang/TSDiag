"""Corruption transforms for time-series."""
from __future__ import annotations

import numpy as np

from tsdiag.core import Transform, _spawn


class RandomMask(Transform):
    """Set a fraction of values to NaN.

    Parameters
    ----------
    p : float
        Fraction of values to mask (0 < p < 1).
    mechanism : str
        Missing data mechanism.  One of:

        * ``'MCAR'`` – Missing Completely At Random: each value independently
          masked with probability ``p``.
        * ``'MAR'``  – Missing At Random: probability of masking at time ``t``
          depends on the previous observed value (higher amplitude → more likely
          to be masked).
        * ``'MNAR'`` – Missing Not At Random: values with larger absolute
          magnitude are more likely to be masked.
    """

    name = "RandomMask"

    def __init__(self, p: float = 0.1, mechanism: str = "MCAR"):
        if mechanism not in ("MCAR", "MAR", "MNAR"):
            raise ValueError(f"mechanism must be 'MCAR', 'MAR', or 'MNAR'; got '{mechanism}'")
        if not 0 < p < 1:
            raise ValueError(f"p must be in (0, 1); got {p}")
        self.p = p
        self.mechanism = mechanism

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        y = x.copy().astype(float)
        n, T, C = x.shape

        if self.mechanism == "MCAR":
            mask = rng.random(x.shape) < self.p

        elif self.mechanism == "MAR":
            # P(mask_t | x_{t-1}): higher |x_{t-1}| → higher probability
            # Use sigmoid scaling: prob_t = p * sigmoid(2 * |x_{t-1}| / mad)
            mask = np.zeros(x.shape, dtype=bool)
            abs_x = np.abs(x)
            mad = np.median(abs_x) + 1e-8
            for t in range(T):
                prev = abs_x[:, t - 1, :] if t > 0 else np.zeros((n, C))
                prob = self.p * 2.0 * (1.0 / (1.0 + np.exp(-2.0 * prev / mad)))
                prob = np.clip(prob, 0.0, 1.0)
                mask[:, t, :] = rng.random((n, C)) < prob

        elif self.mechanism == "MNAR":
            # Higher |x_t| → higher probability of being masked
            abs_x = np.abs(x)
            quantile_p = np.quantile(abs_x, 1.0 - self.p)
            mask = abs_x >= quantile_p

        y[mask] = np.nan
        return y

    def sample(self, n, T, rng):
        raise NotImplementedError


class IrregularSampling(Transform):
    """Replace uniform sampling with Poisson-spaced observations.

    Values at the Poisson event times are linearly interpolated from the
    original uniformly-sampled series, then resampled back onto the
    original time grid.

    Parameters
    ----------
    rate : float
        Expected observations per unit time.  ``rate=1.0`` is uniform.
        ``rate < 1.0`` gives sparser sampling (more interpolation).
    """

    name = "IrregularSampling"

    def __init__(self, rate: float = 1.0):
        if rate <= 0:
            raise ValueError(f"rate must be positive; got {rate}")
        self.rate = rate

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n, T, C = x.shape
        result = np.empty_like(x)
        t_uniform = np.arange(T, dtype=float)

        for i in range(n):
            # Generate Poisson inter-arrival times
            inter = rng.exponential(1.0 / self.rate, size=T * 2 + 10)
            t_events = np.cumsum(inter)
            # Clip to [0, T-1]
            t_events = t_events[t_events < T]
            if len(t_events) < 2:
                result[i] = x[i]
                continue
            # Linearly interpolate series at event times
            for c in range(C):
                vals_at_events = np.interp(t_events, t_uniform, x[i, :, c])
                # Resample back to uniform grid
                result[i, :, c] = np.interp(t_uniform, t_events, vals_at_events)

        return result

    def sample(self, n, T, rng):
        raise NotImplementedError


class Quantize(Transform):
    """Round each series to ``2^bits`` evenly-spaced levels.

    Levels span the full value range of the series.

    Parameters
    ----------
    bits : int
        Number of bits.  ``bits=8`` gives 256 levels.
    """

    name = "Quantize"

    def __init__(self, bits: int = 8):
        if bits < 1:
            raise ValueError(f"bits must be >= 1; got {bits}")
        self.bits = bits

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n_levels = 2 ** self.bits
        result = np.empty_like(x)
        for i in range(x.shape[0]):
            xi = x[i]
            xmin = xi.min()
            xmax = xi.max()
            if xmax == xmin:
                result[i] = xi
                continue
            # Map to [0, n_levels - 1], round, map back
            scaled = (xi - xmin) / (xmax - xmin) * (n_levels - 1)
            quantized = np.round(scaled)
            result[i] = quantized / (n_levels - 1) * (xmax - xmin) + xmin
        return result

    def sample(self, n, T, rng):
        raise NotImplementedError


class SensorDrift(Transform):
    """Add a slow linear drift.

    The drift magnitude scales with the signal standard deviation.

    Parameters
    ----------
    drift_per_unit_time : float | tuple
        Drift coefficient.  The total drift over ``T`` steps is
        ``drift_per_unit_time * signal_std``.
    """

    name = "SensorDrift"

    def __init__(self, drift_per_unit_time: float | tuple = 0.01):
        self.drift_per_unit_time = drift_per_unit_time

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n, T, C = x.shape
        from tsdiag.transforms.noise import _sample_param
        drift_rates = _sample_param(self.drift_per_unit_time, n, rng)  # (n,)
        # Signal std per (series, channel): shape (n, 1, C)
        sig_std = x.std(axis=1, keepdims=True)
        # Drift ramp: shape (1, T, 1)
        t = np.linspace(0, 1, T)[None, :, None]
        # Per-series drift: (n, 1, 1) * (1, T, 1)
        drift = drift_rates[:, None, None] * sig_std * t
        return x + drift

    def sample(self, n, T, rng):
        raise NotImplementedError
