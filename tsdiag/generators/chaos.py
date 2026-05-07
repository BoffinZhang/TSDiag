"""Chaotic dynamical system generators: LogisticMap, Lorenz, Rossler, MackeyGlass, VanDerPol."""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from tsdiag.core import Generator, _spawn


def _sample_param(param, n: int, rng: np.random.Generator) -> np.ndarray:
    """Return shape (n,) array. If param is a 2-tuple (lo, hi), sample uniformly; else broadcast scalar."""
    if isinstance(param, (tuple, list)) and len(param) == 2:
        lo, hi = float(param[0]), float(param[1])
        return rng.uniform(lo, hi, size=n)
    return np.full(n, float(param))


# ---------------------------------------------------------------------------
# LogisticMap
# ---------------------------------------------------------------------------

class LogisticMap(Generator):
    """x_{t+1} = r * x_t * (1 - x_t).

    Parameters
    ----------
    r : float | tuple
        Growth rate, typically in [3.57, 4] for chaos.
        If a 2-tuple ``(lo, hi)`` is given, ``r`` is sampled uniformly
        per series.
    burn_in : int
        Steps to discard to let the system settle.
    """

    name = "LogisticMap"

    def __init__(self, r: float | tuple = (3.57, 4.0), burn_in: int = 1000):
        self.r = r
        self.burn_in = int(burn_in)

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rng_r, rng_x0 = _spawn(rng, 2)

        rs = _sample_param(self.r, n, rng_r)
        # Initial condition: uniform in (0, 1), avoiding fixed points 0 and 1
        x0s = rng_x0.uniform(0.01, 0.99, size=n)

        total = T + self.burn_in
        data = np.empty((n, T, 1), dtype=np.float64)

        for i in range(n):
            x = x0s[i]
            r_i = rs[i]
            for _ in range(self.burn_in):
                x = r_i * x * (1.0 - x)
            series = np.empty(T, dtype=np.float64)
            for t in range(T):
                x = r_i * x * (1.0 - x)
                series[t] = x
            data[i, :, 0] = series

        return data, {
            "generator": self.name,
            "params": {"r": self.r, "burn_in": self.burn_in},
        }


# ---------------------------------------------------------------------------
# Lorenz
# ---------------------------------------------------------------------------

class Lorenz(Generator):
    """Lorenz attractor ODE.

    dx/dt = sigma*(y-x)
    dy/dt = x*(rho-z) - y
    dz/dt = x*y - beta*z

    Classic parameters: sigma=10, rho=28, beta=8/3.
    Integrates with solve_ivp RK45, rtol=1e-8, atol=1e-10.
    Emits selected dimensions (default: all 3 -> C=3).

    Parameters
    ----------
    sigma, rho, beta : float
        Lorenz parameters.
    dt : float
        Output time step (use <= 0.01).
    burn_in : int
        Burn-in steps (1000-5000) to reach attractor.
    emit_dims : list[int] or None
        Which dimensions to output (0=x, 1=y, 2=z). Default [0, 1, 2].
    """

    name = "Lorenz"

    def __init__(
        self,
        sigma: float = 10.0,
        rho: float = 28.0,
        beta: float = 8 / 3,
        dt: float = 0.01,
        burn_in: int = 2000,
        emit_dims=None,
    ):
        self.sigma = float(sigma)
        self.rho = float(rho)
        self.beta = float(beta)
        self.dt = float(dt)
        self.burn_in = int(burn_in)
        self.emit_dims = list(emit_dims) if emit_dims is not None else [0, 1, 2]

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rngs = _spawn(rng, n)
        sigma = self.sigma
        rho = self.rho
        beta = self.beta
        dt = self.dt
        burn_in = self.burn_in
        total = T + burn_in

        t_eval = np.arange(total) * dt

        C = len(self.emit_dims)
        data = np.empty((n, T, C), dtype=np.float64)

        def _lorenz(t, y):
            x_, y_, z_ = y
            return [
                sigma * (y_ - x_),
                x_ * (rho - z_) - y_,
                x_ * y_ - beta * z_,
            ]

        for i in range(n):
            rng_i = rngs[i]
            # Initial condition near (0, 1, 0) with small noise
            y0 = np.array([0.0, 1.0, 0.0]) + rng_i.standard_normal(3) * 0.1

            sol = solve_ivp(
                _lorenz,
                t_span=(t_eval[0], t_eval[-1]),
                y0=y0,
                method="RK45",
                t_eval=t_eval,
                rtol=1e-8,
                atol=1e-10,
            )

            traj = sol.y  # shape (3, total)
            if not np.all(np.isfinite(traj)):
                raise RuntimeError(
                    f"Lorenz integration produced NaN/Inf for batch element {i}."
                )

            for c_idx, dim in enumerate(self.emit_dims):
                data[i, :, c_idx] = traj[dim, burn_in:]

        return data, {
            "generator": self.name,
            "params": {
                "sigma": self.sigma,
                "rho": self.rho,
                "beta": self.beta,
                "dt": self.dt,
                "burn_in": self.burn_in,
                "emit_dims": self.emit_dims,
            },
        }


# ---------------------------------------------------------------------------
# Rossler
# ---------------------------------------------------------------------------

class Rossler(Generator):
    """Rossler system.

    dx/dt = -y - z
    dy/dt = x + a*y
    dz/dt = b + z*(x - c)

    Classic parameters: a=0.2, b=0.2, c=5.7.

    Parameters
    ----------
    a, b, c : float
        Rossler parameters.
    dt : float
        Output time step.
    burn_in : int
        Burn-in steps.
    emit_dims : list[int] or None
        Which dimensions to output (0=x, 1=y, 2=z). Default [0, 1, 2].
    """

    name = "Rossler"

    def __init__(
        self,
        a: float = 0.2,
        b: float = 0.2,
        c: float = 5.7,
        dt: float = 0.05,
        burn_in: int = 1000,
        emit_dims=None,
    ):
        self.a = float(a)
        self.b = float(b)
        self.c = float(c)
        self.dt = float(dt)
        self.burn_in = int(burn_in)
        self.emit_dims = list(emit_dims) if emit_dims is not None else [0, 1, 2]

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rngs = _spawn(rng, n)
        a = self.a
        b = self.b
        c = self.c
        dt = self.dt
        burn_in = self.burn_in
        total = T + burn_in

        t_eval = np.arange(total) * dt

        C = len(self.emit_dims)
        data = np.empty((n, T, C), dtype=np.float64)

        def _rossler(t, y):
            x_, y_, z_ = y
            return [
                -y_ - z_,
                x_ + a * y_,
                b + z_ * (x_ - c),
            ]

        for i in range(n):
            rng_i = rngs[i]
            # Initial condition near (0, 0, 0) with small noise
            y0 = np.array([0.0, 0.0, 0.0]) + rng_i.standard_normal(3) * 0.1

            sol = solve_ivp(
                _rossler,
                t_span=(t_eval[0], t_eval[-1]),
                y0=y0,
                method="RK45",
                t_eval=t_eval,
                rtol=1e-8,
                atol=1e-10,
            )

            traj = sol.y  # shape (3, total)
            if not np.all(np.isfinite(traj)):
                raise RuntimeError(
                    f"Rossler integration produced NaN/Inf for batch element {i}."
                )

            for c_idx, dim in enumerate(self.emit_dims):
                data[i, :, c_idx] = traj[dim, burn_in:]

        return data, {
            "generator": self.name,
            "params": {
                "a": self.a,
                "b": self.b,
                "c": self.c,
                "dt": self.dt,
                "burn_in": self.burn_in,
                "emit_dims": self.emit_dims,
            },
        }


# ---------------------------------------------------------------------------
# MackeyGlass
# ---------------------------------------------------------------------------

def _mackey_glass(
    beta: float,
    gamma: float,
    tau: int,
    n_exp: float,
    dt: float,
    T: int,
    burn_in: int,
    x0_seq,
    rng: np.random.Generator,
) -> np.ndarray:
    """Ring-buffer Euler integration of the Mackey-Glass DDE.

    dx/dt = beta * x(t-tau) / (1 + x(t-tau)^n_exp) - gamma * x(t)
    """
    total = T + burn_in
    # x0_seq: initial history of length tau
    buf = list(x0_seq)
    result = []
    for t in range(total):
        x_tau = buf[-tau]  # x(t - tau)
        dx = beta * x_tau / (1 + x_tau ** n_exp) - gamma * buf[-1]
        x_new = buf[-1] + dx * dt
        buf.append(x_new)
        if len(buf) > tau + 1:
            buf.pop(0)
        result.append(x_new)
    return np.array(result[burn_in:])


class MackeyGlass(Generator):
    """Mackey-Glass delay differential equation.

    dx/dt = beta * x(t-tau) / (1 + x(t-tau)^n) - gamma * x(t)

    Uses a ring-buffer Euler scheme.

    Parameters
    ----------
    beta : float
        Default 0.2.
    gamma : float
        Default 0.1.
    tau : int
        Delay in discrete steps. Default 17 (chaotic regime).
    n : float
        Exponent. Default 10.
    dt : float
        Time step. Default 0.1.
    burn_in : int
        Default 1000.
    """

    name = "MackeyGlass"

    def __init__(
        self,
        beta: float = 0.2,
        gamma: float = 0.1,
        tau: int = 17,
        n: float = 10,
        dt: float = 0.1,
        burn_in: int = 1000,
    ):
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.tau = int(tau)
        self.n = float(n)
        self.dt = float(dt)
        self.burn_in = int(burn_in)

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rngs = _spawn(rng, n)
        data = np.empty((n, T, 1), dtype=np.float64)

        for i in range(n):
            rng_i = rngs[i]
            # Initial history: random values near the attractor neighbourhood
            x0_seq = rng_i.uniform(0.5, 1.5, size=self.tau)
            series = _mackey_glass(
                beta=self.beta,
                gamma=self.gamma,
                tau=self.tau,
                n_exp=self.n,
                dt=self.dt,
                T=T,
                burn_in=self.burn_in,
                x0_seq=x0_seq,
                rng=rng_i,
            )
            if not np.all(np.isfinite(series)):
                raise RuntimeError(
                    f"MackeyGlass integration produced NaN/Inf for batch element {i}."
                )
            data[i, :, 0] = series

        return data, {
            "generator": self.name,
            "params": {
                "beta": self.beta,
                "gamma": self.gamma,
                "tau": self.tau,
                "n": self.n,
                "dt": self.dt,
                "burn_in": self.burn_in,
            },
        }


# ---------------------------------------------------------------------------
# VanDerPol
# ---------------------------------------------------------------------------

class VanDerPol(Generator):
    """Van der Pol oscillator.

    d^2x/dt^2 - mu*(1-x^2)*dx/dt + x = 0

    Rewritten as:
        dx/dt = y
        dy/dt = mu*(1-x^2)*y - x

    Parameters
    ----------
    mu : float | tuple
        Nonlinearity parameter. If tuple ``(lo, hi)``, sampled per series.
        Large mu (e.g. > 1) gives relaxation oscillations.
    dt : float
        Output time step.
    burn_in : int
        Burn-in steps.
    emit_dims : list[int] or None
        Which dimensions to output (0=x, 1=y). Default [0, 1].
    """

    name = "VanDerPol"

    def __init__(
        self,
        mu: float | tuple = 1.0,
        dt: float = 0.05,
        burn_in: int = 1000,
        emit_dims=None,
    ):
        self.mu = mu
        self.dt = float(dt)
        self.burn_in = int(burn_in)
        self.emit_dims = list(emit_dims) if emit_dims is not None else [0, 1]

    def sample(self, n: int, T: int, rng: np.random.Generator):
        rng_mu, rng_ic = _spawn(rng, 2)
        rngs_ic = _spawn(rng_ic, n)

        mus = _sample_param(self.mu, n, rng_mu)

        dt = self.dt
        burn_in = self.burn_in
        total = T + burn_in

        t_eval = np.arange(total) * dt

        C = len(self.emit_dims)
        data = np.empty((n, T, C), dtype=np.float64)

        for i in range(n):
            mu_i = mus[i]

            def _vdp(t, y, mu=mu_i):
                x_, v_ = y
                return [v_, mu * (1.0 - x_ ** 2) * v_ - x_]

            # Initial condition near (2, 0) — near the limit cycle
            y0 = np.array([2.0, 0.0]) + rngs_ic[i].standard_normal(2) * 0.1

            sol = solve_ivp(
                _vdp,
                t_span=(t_eval[0], t_eval[-1]),
                y0=y0,
                method="RK45",
                t_eval=t_eval,
                rtol=1e-8,
                atol=1e-10,
            )

            traj = sol.y  # shape (2, total)
            if not np.all(np.isfinite(traj)):
                raise RuntimeError(
                    f"VanDerPol integration produced NaN/Inf for batch element {i}."
                )

            for c_idx, dim in enumerate(self.emit_dims):
                data[i, :, c_idx] = traj[dim, burn_in:]

        return data, {
            "generator": self.name,
            "params": {
                "mu": self.mu,
                "dt": self.dt,
                "burn_in": self.burn_in,
                "emit_dims": self.emit_dims,
            },
        }
