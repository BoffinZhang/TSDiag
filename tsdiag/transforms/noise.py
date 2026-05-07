"""Noise transform modules for TSDiag.

SNR convention
--------------
Signal-to-noise ratio (SNR) is computed **per (series, channel)** as::

    SNR_dB = 10 * log10(signal_power / noise_power)

where ``signal_power = x.var(axis=-2)`` (variance along the time axis).
This is a *per-series* convention; global or per-batch SNR conventions exist
but are NOT used here, as they lead to silent inconsistencies.
"""
from __future__ import annotations

import numpy as np

from tsdiag.core import Transform, _spawn


def _sample_param(param, n: int, rng: np.random.Generator) -> np.ndarray:
    """Return shape (n,) array of sampled parameter values."""
    if isinstance(param, (tuple, list)) and len(param) == 2:
        lo, hi = float(param[0]), float(param[1])
        return rng.uniform(lo, hi, size=n)
    return np.full(n, float(param))


class AddGaussian(Transform):
    """Add Gaussian noise calibrated to a target SNR (in dB).

    SNR is computed per (series, channel) — see module docstring.

    Parameters
    ----------
    snr_db : float | tuple
        Target SNR in decibels.  ``float('inf')`` produces zero noise.
        If a tuple ``(lo, hi)``, each series gets an independently sampled SNR.
    """

    name = "AddGaussian"

    def __init__(self, snr_db: float | tuple = 10.0):
        self.snr_db = snr_db

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = x.shape[0]
        rng_p, rng_n = _spawn(rng, 2)
        snr_vals = _sample_param(self.snr_db, n, rng_p)  # (n,)

        # signal power per (series, channel): shape (n, 1, C)
        sig_pow = x.var(axis=1, keepdims=True)  # (n, 1, C)

        # noise power: shape (n, 1, 1) broadcast over time/channel
        snr_vals = snr_vals[:, None, None]  # (n, 1, 1)
        noise_pow = np.where(
            np.isinf(snr_vals),
            0.0,
            sig_pow / (10.0 ** (snr_vals / 10.0)),
        )
        noise = rng_n.standard_normal(x.shape) * np.sqrt(noise_pow)
        return x + noise

    def sample(self, n: int, T: int, rng: np.random.Generator):
        raise NotImplementedError("AddGaussian must be used with >> operator (Pipe).")


class AddStudentT(Transform):
    """Add heavy-tailed Student-t noise calibrated to a target SNR (in dB).

    The raw t-distributed sample is rescaled so that its variance matches
    the target noise power derived from the SNR.

    Parameters
    ----------
    snr_db : float | tuple
        Target SNR in dB.
    df : float
        Degrees of freedom (> 2 required for finite variance).
    """

    name = "AddStudentT"

    def __init__(self, snr_db: float | tuple = 10.0, df: float = 3.0):
        if df <= 2:
            raise ValueError("df must be > 2 for finite variance.")
        self.snr_db = snr_db
        self.df = df

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = x.shape[0]
        rng_p, rng_n = _spawn(rng, 2)
        snr_vals = _sample_param(self.snr_db, n, rng_p)[:, None, None]

        sig_pow = x.var(axis=1, keepdims=True)
        noise_pow = np.where(
            np.isinf(snr_vals),
            0.0,
            sig_pow / (10.0 ** (snr_vals / 10.0)),
        )

        # t-distribution variance = df/(df-2); rescale so variance = noise_pow
        t_var = self.df / (self.df - 2.0)
        raw_noise = rng_n.standard_t(self.df, size=x.shape)
        noise = raw_noise * np.sqrt(noise_pow / t_var)
        return x + noise

    def sample(self, n: int, T: int, rng: np.random.Generator):
        raise NotImplementedError("AddStudentT must be used with >> operator (Pipe).")


# ---------------------------------------------------------------------------
# Phase 3 noise extensions
# ---------------------------------------------------------------------------


class AddLaplace(Transform):
    """Add Laplace-distributed noise calibrated to a target SNR (in dB).

    Parameters
    ----------
    snr_db : float | tuple
    """

    name = "AddLaplace"

    def __init__(self, snr_db: float | tuple = 10.0):
        self.snr_db = snr_db

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = x.shape[0]
        rng_p, rng_n = _spawn(rng, 2)
        snr_vals = _sample_param(self.snr_db, n, rng_p)[:, None, None]
        sig_pow = x.var(axis=1, keepdims=True)
        noise_pow = np.where(np.isinf(snr_vals), 0.0, sig_pow / (10.0 ** (snr_vals / 10.0)))
        # Laplace(0, b) has variance 2*b^2 → b = sqrt(noise_pow/2)
        b = np.sqrt(noise_pow / 2.0)
        noise = rng_n.laplace(0.0, np.where(b == 0, 1.0, b), size=x.shape) * (b > 0)
        return x + noise

    def sample(self, n, T, rng):
        raise NotImplementedError


class AddWeibull(Transform):
    """Add Weibull-distributed noise (centered) calibrated to a target SNR.

    Parameters
    ----------
    snr_db : float | tuple
    shape : float
        Weibull shape parameter k > 0.
    """

    name = "AddWeibull"

    def __init__(self, snr_db: float | tuple = 10.0, shape: float = 2.0):
        self.snr_db = snr_db
        self.shape = shape

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = x.shape[0]
        rng_p, rng_n = _spawn(rng, 2)
        snr_vals = _sample_param(self.snr_db, n, rng_p)[:, None, None]
        sig_pow = x.var(axis=1, keepdims=True)
        noise_pow = np.where(np.isinf(snr_vals), 0.0, sig_pow / (10.0 ** (snr_vals / 10.0)))

        from scipy.special import gamma as _gamma

        k = self.shape
        # Weibull(k, lambda): variance = lambda^2 * (Gamma(1+2/k) - Gamma(1+1/k)^2)
        weibull_var = _gamma(1 + 2 / k) - _gamma(1 + 1 / k) ** 2
        mean_factor = _gamma(1 + 1 / k)
        scale = np.sqrt(noise_pow / weibull_var)
        raw = rng_n.weibull(k, size=x.shape) * scale
        # Center by subtracting expected mean
        centered = raw - scale * mean_factor
        return x + centered

    def sample(self, n, T, rng):
        raise NotImplementedError


class EpsilonContaminated(Transform):
    """Epsilon-contaminated Gaussian noise: (1-eps)*N(0,sig) + eps*N(0,K*sig).

    Parameters
    ----------
    snr_db : float | tuple
    eps : float
        Contamination fraction.
    K : float
        Variance ratio of the contaminating component.
    """

    name = "EpsilonContaminated"

    def __init__(self, snr_db: float | tuple = 10.0, eps: float = 0.05, K: float = 10.0):
        self.snr_db = snr_db
        self.eps = eps
        self.K = K

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = x.shape[0]
        rng_p, rng_n, rng_c = _spawn(rng, 3)
        snr_vals = _sample_param(self.snr_db, n, rng_p)[:, None, None]
        sig_pow = x.var(axis=1, keepdims=True)
        # Effective variance of mixture: (1-eps)*sigma^2 + eps*K*sigma^2 = sigma^2 * (1-eps+eps*K)
        noise_pow = np.where(np.isinf(snr_vals), 0.0, sig_pow / (10.0 ** (snr_vals / 10.0)))
        mix_scale = 1.0 - self.eps + self.eps * self.K
        sigma = np.sqrt(noise_pow / mix_scale)

        normal_noise = rng_n.standard_normal(x.shape) * sigma
        contamination = rng_c.standard_normal(x.shape) * sigma * np.sqrt(self.K)
        mask = rng_c.random(x.shape) < self.eps
        noise = np.where(mask, contamination, normal_noise)
        return x + noise

    def sample(self, n, T, rng):
        raise NotImplementedError


class ColoredNoise(Transform):
    """Generate colored noise with spectral density |f|^(-alpha) via FFT.

    Parameters
    ----------
    snr_db : float | tuple
    alpha : float
        Spectral exponent. ``alpha=0`` is white noise, ``alpha=1`` is pink noise.
    """

    name = "ColoredNoise"

    def __init__(self, snr_db: float | tuple = 10.0, alpha: float = 1.0):
        self.snr_db = snr_db
        self.alpha = alpha

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n, T, C = x.shape
        rng_p, rng_n = _spawn(rng, 2)
        snr_vals = _sample_param(self.snr_db, n, rng_p)[:, None, None]
        sig_pow = x.var(axis=1, keepdims=True)
        noise_pow = np.where(np.isinf(snr_vals), 0.0, sig_pow / (10.0 ** (snr_vals / 10.0)))

        white = rng_n.standard_normal((n, T, C))
        freqs = np.fft.rfftfreq(T)
        freqs[0] = 1.0  # avoid division by zero
        power_spectrum = freqs ** (-self.alpha / 2.0)
        power_spectrum[0] = 0.0  # zero DC component

        # Apply coloring in frequency domain
        f_white = np.fft.rfft(white, axis=1)
        f_colored = f_white * power_spectrum[None, :, None]
        colored = np.fft.irfft(f_colored, n=T, axis=1)

        # Normalize to target noise power
        current_var = colored.var(axis=1, keepdims=True) + 1e-12
        colored = colored * np.sqrt(noise_pow / current_var)
        return x + colored

    def sample(self, n, T, rng):
        raise NotImplementedError


class Heteroscedastic(Transform):
    """Amplitude-dependent noise: sigma_t = sigma_0 * |signal_t|^gamma.

    Parameters
    ----------
    base_snr_db : float | tuple
    gamma : float
        Exponent of amplitude dependence. ``gamma=1`` gives linear scaling.
    """

    name = "Heteroscedastic"

    def __init__(self, base_snr_db: float | tuple = 10.0, gamma: float = 1.0):
        self.base_snr_db = base_snr_db
        self.gamma = gamma

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = x.shape[0]
        rng_p, rng_n = _spawn(rng, 2)
        snr_vals = _sample_param(self.base_snr_db, n, rng_p)[:, None, None]
        sig_pow = x.var(axis=1, keepdims=True)
        base_noise_pow = np.where(np.isinf(snr_vals), 0.0, sig_pow / (10.0 ** (snr_vals / 10.0)))
        sigma_0 = np.sqrt(base_noise_pow)
        local_sigma = sigma_0 * (np.abs(x) ** self.gamma)
        noise = rng_n.standard_normal(x.shape) * local_sigma
        return x + noise

    def sample(self, n, T, rng):
        raise NotImplementedError


class Multiplicative(Transform):
    """Multiplicative noise: y = signal * (1 + eps) where eps has target SNR.

    The SNR here refers to the signal-to-noise ratio of the additive perturbation
    ``signal * eps``, computed relative to the signal power.

    Parameters
    ----------
    snr_db : float | tuple
    """

    name = "Multiplicative"

    def __init__(self, snr_db: float | tuple = 10.0):
        self.snr_db = snr_db

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = x.shape[0]
        rng_p, rng_n = _spawn(rng, 2)
        snr_vals = _sample_param(self.snr_db, n, rng_p)[:, None, None]
        # SNR = signal_pow / (signal_pow * eps_var) => eps_var = 10^(-SNR/10)
        eps_var = np.where(np.isinf(snr_vals), 0.0, 10.0 ** (-snr_vals / 10.0))
        eps = rng_n.standard_normal(x.shape) * np.sqrt(eps_var)
        return x * (1.0 + eps)

    def sample(self, n, T, rng):
        raise NotImplementedError


class AddPoisson(Transform):
    """Add Poisson noise: noisy = Poisson(max(signal + offset, 0)) - offset.

    The signal is shifted to be non-negative before applying Poisson, then
    shifted back. This is suitable for count-like or non-negative signals.

    Parameters
    ----------
    scale : float
        Scaling factor applied to the signal before Poisson sampling.
        Higher values reduce relative noise (SNR ~ sqrt(scale * signal)).
    """

    name = "AddPoisson"

    def __init__(self, scale: float = 1.0):
        self.scale = float(scale)

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        # Shift to non-negative per (series, channel)
        mins = x.min(axis=1, keepdims=True)
        shifted = (x - mins) * self.scale
        # Poisson sampling
        noisy = rng.poisson(np.maximum(shifted, 0)).astype(np.float64)
        # Shift back and unscale
        return noisy / self.scale + mins

    def sample(self, n, T, rng):
        raise NotImplementedError


class AddPointAnomaly(Transform):
    """Inject random point anomalies (spikes) into the series.

    Parameters
    ----------
    ratio : float
        Fraction of time steps affected (per series).
    amplitude_range : tuple (lo, hi)
        Spike amplitude as fraction of signal range.
    """

    name = "AddPointAnomaly"

    def __init__(self, ratio: float = 0.05, amplitude_range: tuple = (0.1, 0.3)):
        self.ratio = float(ratio)
        self.amplitude_range = tuple(amplitude_range)

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n, T, C = x.shape
        rng_pos, rng_amp, rng_sign = _spawn(rng, 3)
        result = x.copy()

        for i in range(n):
            for c in range(C):
                sig_range = x[i, :, c].max() - x[i, :, c].min()
                if sig_range < 1e-12:
                    sig_range = 1.0
                num_anomalies = max(1, int(T * self.ratio))
                positions = rng_pos.choice(T, size=num_anomalies, replace=False)
                lo, hi = self.amplitude_range
                amplitudes = rng_amp.uniform(lo, hi, size=num_anomalies) * sig_range
                signs = rng_sign.choice([-1.0, 1.0], size=num_anomalies)
                result[i, positions, c] += signs * amplitudes

        return result

    def sample(self, n, T, rng):
        raise NotImplementedError


class AddPulseAnomaly(Transform):
    """Inject contiguous pulse anomalies into the series.

    Parameters
    ----------
    num_pulses : int
        Number of pulse anomalies per series.
    width_range : tuple (lo, hi)
        Pulse width in time steps.
    amplitude_range : tuple (lo, hi)
        Pulse amplitude as fraction of signal range.
    """

    name = "AddPulseAnomaly"

    def __init__(self, num_pulses: int = 3, width_range: tuple = (10, 30),
                 amplitude_range: tuple = (0.1, 0.3)):
        self.num_pulses = int(num_pulses)
        self.width_range = tuple(width_range)
        self.amplitude_range = tuple(amplitude_range)

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n, T, C = x.shape
        rng_pos, rng_w, rng_amp, rng_sign = _spawn(rng, 4)
        result = x.copy()

        for i in range(n):
            for c in range(C):
                sig_range = x[i, :, c].max() - x[i, :, c].min()
                if sig_range < 1e-12:
                    sig_range = 1.0
                lo_w, hi_w = self.width_range
                lo_a, hi_a = self.amplitude_range

                for _ in range(self.num_pulses):
                    width = rng_w.integers(lo_w, hi_w + 1)
                    if T - width <= 0:
                        continue
                    pos = rng_pos.integers(0, T - width)
                    amp = rng_amp.uniform(lo_a, hi_a) * sig_range
                    sign = rng_sign.choice([-1.0, 1.0])
                    result[i, pos:pos + width, c] += sign * amp

        return result

    def sample(self, n, T, rng):
        raise NotImplementedError
