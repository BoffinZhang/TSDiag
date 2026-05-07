"""Seasonality generators: Fourier harmonics, multi-scale compositions, and waveforms."""
from __future__ import annotations

import numpy as np
from scipy import signal as sp_signal

from tsdiag.core import Generator


def _sample_param(param, n: int, rng: np.random.Generator) -> np.ndarray:
    """Return a (n, 1) array for a scalar-or-tuple parameter.

    If *param* is a tuple ``(lo, hi)``, draw ``n`` uniform samples; otherwise
    broadcast the scalar to every series.
    """
    if isinstance(param, tuple):
        lo, hi = param
        return rng.uniform(lo, hi, size=(n, 1))
    return np.full((n, 1), float(param))


class Fourier(Generator):
    """y_t = sum_k A_k * sin(2*pi*k*t/P + phi_k)

    Parameters
    ----------
    amplitudes : list of float
        Amplitude of each harmonic (length K).  Harmonic indices are
        ``1, 2, ..., K`` (i.e. the k-th element has frequency k/P).
    period : float | tuple
        Period in units of time steps.  If a tuple ``(lo, hi)``, a fresh
        period is drawn uniformly per series.
    phase : float | tuple
        Phase offset shared across harmonics.  Default ``(0, 2*pi)`` draws
        a fresh phase per series from the full circle.
    """

    name = "Fourier"

    def __init__(
        self,
        amplitudes: list,
        period,
        phase=(0.0, 6.283185307179586),
    ):
        self.amplitudes = list(amplitudes)
        self.period = period
        self.phase = phase

    def sample(self, n: int, T: int, rng: np.random.Generator):
        t = np.arange(T)  # shape (T,)

        # Per-series period and phase: shapes (n, 1) for broadcasting over T
        P = _sample_param(self.period, n, rng)    # (n, 1)
        phi = _sample_param(self.phase, n, rng)   # (n, 1)

        # Accumulate harmonics; t broadcast gives (n, T)
        data = np.zeros((n, T))
        for k, A_k in enumerate(self.amplitudes, start=1):
            data += A_k * np.sin(2.0 * np.pi * k * t / P + phi)

        data = data[:, :, np.newaxis]  # (n, T, 1)

        meta = {
            "generator": self.name,
            "params": {
                "amplitudes": self.amplitudes,
                "period": self.period,
                "phase": self.phase,
            },
        }
        return data, meta


class MultiScale(Generator):
    """Sum of multiple :class:`Fourier` components with different periods.

    Each component is sampled independently (with its own RNG child stream)
    and the results are summed element-wise.

    Parameters
    ----------
    components : list[Fourier]
        Each component is a :class:`Fourier` instance sampled independently.
    """

    name = "MultiScale"

    def __init__(self, components: list):
        self.components = list(components)

    def sample(self, n: int, T: int, rng: np.random.Generator):
        # Spawn one child RNG per component so sampling is reproducible and
        # independent of the number of components.
        from tsdiag.core import _spawn
        child_rngs = _spawn(rng, len(self.components))

        data = np.zeros((n, T, 1))
        component_metas = []
        for comp, child_rng in zip(self.components, child_rngs):
            x, m = comp.sample(n, T, child_rng)
            data += x
            component_metas.append(m)

        meta = {
            "generator": self.name,
            "params": {
                "n_components": len(self.components),
            },
            "components": component_metas,
        }
        return data, meta


class Triangle(Generator):
    """Triangle wave: y_t = A * triangle(2*pi*f*t + phi).

    Parameters
    ----------
    amplitude : float or tuple (lo, hi)
        Peak amplitude.
    frequency : float or tuple (lo, hi)
        Frequency in cycles per time step.
    phase : float or tuple (lo, hi)
        Phase offset.
    """

    name = "Triangle"

    def __init__(self, amplitude=1.0, frequency=0.05, phase=(0.0, 6.283185307179586)):
        self.amplitude = amplitude
        self.frequency = frequency
        self.phase = phase

    def sample(self, n: int, T: int, rng: np.random.Generator):
        t = np.arange(T)
        A = _sample_param(self.amplitude, n, rng)  # (n, 1)
        f = _sample_param(self.frequency, n, rng)  # (n, 1)
        phi = _sample_param(self.phase, n, rng)    # (n, 1)
        # sawtooth with width=0.5 gives triangle wave
        data = A * sp_signal.sawtooth(2 * np.pi * f * t + phi, 0.5)
        data = data[:, :, np.newaxis]  # (n, T, 1)
        meta = {
            "generator": self.name,
            "params": {"amplitude": self.amplitude, "frequency": self.frequency, "phase": self.phase},
        }
        return data, meta


class Sawtooth(Generator):
    """Sawtooth wave: y_t = A * sawtooth(2*pi*f*t + phi).

    Parameters
    ----------
    amplitude : float or tuple (lo, hi)
        Peak amplitude.
    frequency : float or tuple (lo, hi)
        Frequency in cycles per time step.
    phase : float or tuple (lo, hi)
        Phase offset.
    """

    name = "Sawtooth"

    def __init__(self, amplitude=1.0, frequency=0.05, phase=(0.0, 6.283185307179586)):
        self.amplitude = amplitude
        self.frequency = frequency
        self.phase = phase

    def sample(self, n: int, T: int, rng: np.random.Generator):
        t = np.arange(T)
        A = _sample_param(self.amplitude, n, rng)
        f = _sample_param(self.frequency, n, rng)
        phi = _sample_param(self.phase, n, rng)
        data = A * sp_signal.sawtooth(2 * np.pi * f * t + phi)
        data = data[:, :, np.newaxis]
        meta = {
            "generator": self.name,
            "params": {"amplitude": self.amplitude, "frequency": self.frequency, "phase": self.phase},
        }
        return data, meta


class Square(Generator):
    """Square wave: y_t = A * sign(sin(2*pi*f*t + phi)).

    Parameters
    ----------
    amplitude : float or tuple (lo, hi)
        Peak amplitude.
    frequency : float or tuple (lo, hi)
        Frequency in cycles per time step.
    phase : float or tuple (lo, hi)
        Phase offset.
    """

    name = "Square"

    def __init__(self, amplitude=1.0, frequency=0.05, phase=(0.0, 6.283185307179586)):
        self.amplitude = amplitude
        self.frequency = frequency
        self.phase = phase

    def sample(self, n: int, T: int, rng: np.random.Generator):
        t = np.arange(T)
        A = _sample_param(self.amplitude, n, rng)
        f = _sample_param(self.frequency, n, rng)
        phi = _sample_param(self.phase, n, rng)
        data = A * sp_signal.square(2 * np.pi * f * t + phi)
        data = data[:, :, np.newaxis]
        meta = {
            "generator": self.name,
            "params": {"amplitude": self.amplitude, "frequency": self.frequency, "phase": self.phase},
        }
        return data, meta


class Sinc(Generator):
    """Sinc wave: y_t = A * sinc(t / scale).

    Uses normalized sinc: sinc(x) = sin(pi*x) / (pi*x).

    Parameters
    ----------
    amplitude : float or tuple (lo, hi)
        Peak amplitude.
    scale : float or tuple (lo, hi)
        Stretching factor (higher = wider main lobe).
    """

    name = "Sinc"

    def __init__(self, amplitude=1.0, scale=(5.0, 20.0)):
        self.amplitude = amplitude
        self.scale = scale

    def sample(self, n: int, T: int, rng: np.random.Generator):
        A = _sample_param(self.amplitude, n, rng)  # (n, 1)
        s = _sample_param(self.scale, n, rng)      # (n, 1)
        # Center time axis around 0
        t = np.linspace(-T / 2, T / 2, T)  # (T,)
        data = A * np.sinc(t / s)  # (n, T) via broadcast
        data = data[:, :, np.newaxis]
        meta = {
            "generator": self.name,
            "params": {"amplitude": self.amplitude, "scale": self.scale},
        }
        return data, meta


class ExpSine(Generator):
    """Exponential sine wave: y_t = A * exp(sin(2*pi*f*t + phi)).

    Parameters
    ----------
    amplitude : float or tuple (lo, hi)
        Scale factor.
    frequency : float or tuple (lo, hi)
        Frequency in cycles per time step.
    phase : float or tuple (lo, hi)
        Phase offset.
    """

    name = "ExpSine"

    def __init__(self, amplitude=1.0, frequency=0.05, phase=(0.0, 6.283185307179586)):
        self.amplitude = amplitude
        self.frequency = frequency
        self.phase = phase

    def sample(self, n: int, T: int, rng: np.random.Generator):
        t = np.arange(T)
        A = _sample_param(self.amplitude, n, rng)
        f = _sample_param(self.frequency, n, rng)
        phi = _sample_param(self.phase, n, rng)
        data = A * np.exp(np.sin(2 * np.pi * f * t + phi))
        data = data[:, :, np.newaxis]
        meta = {
            "generator": self.name,
            "params": {"amplitude": self.amplitude, "frequency": self.frequency, "phase": self.phase},
        }
        return data, meta
