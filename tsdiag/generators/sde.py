"""Stochastic Differential Equation (SDE) generators."""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from tsdiag.core import Generator, _spawn


def _sample_param(param, n: int, rng: np.random.Generator) -> np.ndarray:
    """Return shape (n,) array. If param is (lo, hi) tuple, sample uniformly; else broadcast scalar."""
    if isinstance(param, (tuple, list)) and len(param) == 2:
        lo, hi = float(param[0]), float(param[1])
        return rng.uniform(lo, hi, size=n)
    return np.full(n, float(param))


def _euler_maruyama_ou(
    theta: float,
    mu: float,
    sigma: float,
    dt: float,
    T: int,
    x0: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Euler-Maruyama discretisation of the OU SDE.

    dX_t = -theta (X_t - mu) dt + sigma dW_t
    """
    x = np.empty(T)
    x[0] = x0
    sqrt_dt = np.sqrt(dt)
    noise = rng.standard_normal(T - 1)
    for t in range(1, T):
        x[t] = x[t - 1] + theta * (mu - x[t - 1]) * dt + sigma * sqrt_dt * noise[t - 1]
    return x


class OrnsteinUhlenbeck(Generator):
    """Ornstein-Uhlenbeck mean-reverting process.

    Discretised with Euler-Maruyama at step ``dt``.

    .. math::

        dX_t = -\\theta (X_t - \\mu) \\,dt + \\sigma \\,dW_t

    Parameters
    ----------
    theta : float | tuple
        Mean-reversion speed.  If tuple ``(lo, hi)``, sampled per series.
    mu : float | tuple
        Long-run mean.
    sigma : float | tuple
        Diffusion coefficient.
    dt : float
        Euler time step.  Must satisfy ``theta * dt < 0.5`` for stability.
    x0 : float | str
        Initial value.  Pass ``"stationary"`` to draw from the stationary
        distribution ``N(mu, sigma^2 / (2*theta))``.

    References
    ----------
    Uhlenbeck, G. E. & Ornstein, L. S. (1930). *Phys. Rev.* 36, 823.
    """

    name = "OrnsteinUhlenbeck"

    def __init__(
        self,
        theta: float | tuple = 1.0,
        mu: float | tuple = 0.0,
        sigma: float | tuple = 1.0,
        dt: float = 0.01,
        x0: float | str = "stationary",
    ):
        self.theta = theta
        self.mu = mu
        self.sigma = sigma
        self.dt = dt
        self.x0 = x0

        # Stability check for scalar theta
        if not isinstance(theta, tuple):
            if float(theta) * dt >= 0.5:
                raise ValueError(
                    f"Stability violated: theta*dt = {float(theta)*dt:.4f} >= 0.5. "
                    "Reduce dt or theta."
                )

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rng_p, rng_x0, rng_s = _spawn(rng, 3)

        thetas = _sample_param(self.theta, n, rng_p)
        mus = _sample_param(self.mu, n, rng_p)
        sigmas = _sample_param(self.sigma, n, rng_p)

        # Validate per-element stability
        if np.any(thetas * self.dt >= 0.5):
            raise ValueError("theta*dt >= 0.5 for some batch elements; reduce dt or theta range.")

        # Initial conditions
        if isinstance(self.x0, str) and self.x0 == "stationary":
            x0s = rng_x0.standard_normal(n) * (sigmas / np.sqrt(2 * thetas)) + mus
        else:
            x0s = np.full(n, float(self.x0))

        data = np.empty((n, T, 1))
        # Vectorized: generate all noise at once (n, T-1)
        noise = rng_s.standard_normal((n, T - 1))
        data[:, 0, 0] = x0s
        sqrt_dt = np.sqrt(self.dt)
        thetas_c = thetas[:, None]  # (n, 1) for broadcasting
        mus_c = mus[:, None]
        sigmas_c = sigmas[:, None]
        for t in range(1, T):
            data[:, t, 0] = (
                data[:, t - 1, 0]
                + thetas_c[:, 0] * (mus_c[:, 0] - data[:, t - 1, 0]) * self.dt
                + sigmas_c[:, 0] * sqrt_dt * noise[:, t - 1]
            )

        return data, {
            "generator": self.name,
            "params": {
                "theta": self.theta,
                "mu": self.mu,
                "sigma": self.sigma,
                "dt": self.dt,
                "x0": self.x0,
            },
        }

    def bayes_optimum(self) -> Optional[Callable[[np.ndarray, int], np.ndarray]]:
        """Return analytic h-step-ahead optimal predictor.

        For the OU process:

        .. math::

            E[X_{t+h} | X_t] = \\mu + (X_t - \\mu) e^{-\\theta h \\Delta t}

        Forecast variance (not returned, for reference):

        .. math::

            \\text{Var}[X_{t+h}|X_t] = \\frac{\\sigma^2}{2\\theta}
            (1 - e^{-2\\theta h \\Delta t})

        Returns
        -------
        Callable
            ``f(context, horizon)`` where context has shape ``(n, t, 1)`` and
            forecast has shape ``(n, horizon, 1)``.
        """
        # Capture scalar params (tuple ranges not supported for analytic oracle)
        if isinstance(self.theta, tuple) or isinstance(self.mu, tuple):
            return None

        theta = float(self.theta)
        mu = float(self.mu)
        dt = self.dt

        def predictor(context: np.ndarray, horizon: int) -> np.ndarray:
            # context: (n, t, 1)
            x_last = context[:, -1:, :]  # (n, 1, 1)
            h = np.arange(1, horizon + 1, dtype=float)  # (horizon,)
            decay = np.exp(-theta * h * dt)  # (horizon,)
            forecast = mu + (x_last - mu) * decay[None, :, None]  # (n, horizon, 1)
            return forecast

        return predictor


# ---------------------------------------------------------------------------
# Phase 3 SDE extensions
# ---------------------------------------------------------------------------


class GeometricBrownianMotion(Generator):
    """Geometric Brownian Motion.

    .. math::

        dX_t = \\mu X_t \\,dt + \\sigma X_t \\,dW_t

    Euler-Maruyama discretisation:
    :math:`X_{t+1} = X_t (1 + \\mu \\Delta t + \\sigma \\sqrt{\\Delta t} Z_t)`.

    Parameters
    ----------
    mu : float | tuple
        Drift coefficient.
    sigma : float | tuple
        Volatility.
    x0 : float | tuple
        Initial value (must be positive).
    dt : float
        Time step.
    """

    name = "GeometricBrownianMotion"

    def __init__(
        self,
        mu: float | tuple = 0.0,
        sigma: float | tuple = 0.2,
        x0: float | tuple = 1.0,
        dt: float = 0.01,
    ):
        self.mu = mu
        self.sigma = sigma
        self.x0 = x0
        self.dt = dt

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rng_p, rng_s = _spawn(rng, 2)
        mus = _sample_param(self.mu, n, rng_p)
        sigmas = _sample_param(self.sigma, n, rng_p)
        x0s = _sample_param(self.x0, n, rng_p)

        sqrt_dt = np.sqrt(self.dt)
        noise = rng_s.standard_normal((n, T - 1))

        data = np.empty((n, T, 1))
        data[:, 0, 0] = x0s
        for t in range(1, T):
            data[:, t, 0] = data[:, t - 1, 0] * (
                1 + mus * self.dt + sigmas * sqrt_dt * noise[:, t - 1]
            )

        return data, {
            "generator": self.name,
            "params": {"mu": self.mu, "sigma": self.sigma, "x0": self.x0, "dt": self.dt},
        }


class CIR(Generator):
    """Cox-Ingersoll-Ross process.

    .. math::

        dX_t = \\kappa (\\theta - X_t) \\,dt + \\sigma \\sqrt{X_t} \\,dW_t

    Feller condition for strict positivity: :math:`2 \\kappa \\theta \\geq \\sigma^2`.
    Values are clipped to a small positive number each step when the condition is violated.

    Parameters
    ----------
    kappa : float | tuple
    theta : float | tuple
    sigma : float | tuple
    x0 : float | tuple or None
        ``None`` uses the stationary mean ``theta``.
    dt : float
    """

    name = "CIR"

    def __init__(
        self,
        kappa: float | tuple = 1.0,
        theta: float | tuple = 0.5,
        sigma: float | tuple = 0.3,
        x0: float | tuple | None = None,
        dt: float = 0.01,
    ):
        self.kappa = kappa
        self.theta = theta
        self.sigma = sigma
        self.x0 = x0
        self.dt = dt

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rng_p, rng_s = _spawn(rng, 2)
        kappas = _sample_param(self.kappa, n, rng_p)
        thetas = _sample_param(self.theta, n, rng_p)
        sigmas = _sample_param(self.sigma, n, rng_p)

        if self.x0 is None:
            x0s = thetas.copy()
        else:
            x0s = _sample_param(self.x0, n, rng_p)

        sqrt_dt = np.sqrt(self.dt)
        noise = rng_s.standard_normal((n, T - 1))

        data = np.empty((n, T, 1))
        data[:, 0, 0] = x0s
        _eps = 1e-8
        for t in range(1, T):
            x_prev = data[:, t - 1, 0]
            x_next = (
                x_prev
                + kappas * (thetas - x_prev) * self.dt
                + sigmas * np.sqrt(np.maximum(x_prev, 0.0)) * sqrt_dt * noise[:, t - 1]
            )
            data[:, t, 0] = np.maximum(x_next, _eps)

        return data, {
            "generator": self.name,
            "params": {"kappa": self.kappa, "theta": self.theta, "sigma": self.sigma, "dt": self.dt},
        }


class JumpDiffusion(Generator):
    """Merton jump-diffusion process.

    .. math::

        dX_t = \\mu \\,dt + \\sigma \\,dW_t + dJ_t

    where :math:`J_t` is a compound Poisson process with Gaussian jump sizes.

    Parameters
    ----------
    mu : float | tuple
        Drift.
    sigma : float | tuple
        Diffusion coefficient.
    jump_rate : float
        Expected number of jumps per unit time (Poisson intensity per dt step
        is ``jump_rate * dt``).
    jump_size_std : float
        Standard deviation of each jump magnitude.
    dt : float
    """

    name = "JumpDiffusion"

    def __init__(
        self,
        mu: float | tuple = 0.0,
        sigma: float | tuple = 0.2,
        jump_rate: float = 5.0,
        jump_size_std: float = 0.1,
        dt: float = 0.01,
    ):
        self.mu = mu
        self.sigma = sigma
        self.jump_rate = jump_rate
        self.jump_size_std = jump_size_std
        self.dt = dt

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rng_p, rng_d, rng_j, rng_js = _spawn(rng, 4)
        mus = _sample_param(self.mu, n, rng_p)
        sigmas = _sample_param(self.sigma, n, rng_p)

        sqrt_dt = np.sqrt(self.dt)
        diffusion_noise = rng_d.standard_normal((n, T - 1))
        # Poisson number of jumps per step
        lam = self.jump_rate * self.dt
        n_jumps = rng_j.poisson(lam, size=(n, T - 1))
        # Sum of Gaussian jump sizes
        jump_contrib = rng_js.standard_normal((n, T - 1)) * self.jump_size_std * np.sqrt(n_jumps)

        data = np.empty((n, T, 1))
        data[:, 0, 0] = 0.0
        for t in range(1, T):
            data[:, t, 0] = (
                data[:, t - 1, 0]
                + mus * self.dt
                + sigmas * sqrt_dt * diffusion_noise[:, t - 1]
                + jump_contrib[:, t - 1]
            )

        return data, {
            "generator": self.name,
            "params": {
                "mu": self.mu,
                "sigma": self.sigma,
                "jump_rate": self.jump_rate,
                "jump_size_std": self.jump_size_std,
                "dt": self.dt,
            },
        }
