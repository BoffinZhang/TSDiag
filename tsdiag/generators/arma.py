"""ARMA-family generators: AR, MA, ARMA, SARIMA."""
from __future__ import annotations

import numpy as np
from statsmodels.tsa.arima_process import ArmaProcess

from tsdiag.core import Generator


def _ar_forecast(context_1d: np.ndarray, phi: list, horizon: int) -> np.ndarray:
    """Yule-Walker h-step ahead forecast for an AR(p) process.

    Parameters
    ----------
    context_1d : np.ndarray
        1-D array of observed values, length >= p.
    phi : list of float
        AR coefficients [phi_1, phi_2, ...].
    horizon : int
        Number of steps ahead to forecast.

    Returns
    -------
    np.ndarray of shape (horizon,)
    """
    phi = np.array(phi)
    p = len(phi)
    buf = list(context_1d[-p:])  # last p values
    preds = []
    for _ in range(horizon):
        y_hat = np.dot(phi, buf[-p:][::-1])
        preds.append(y_hat)
        buf.append(y_hat)
    return np.array(preds)


class AR(Generator):
    """y_t = sum_i phi_i * y_{t-i} + sigma * eps_t,  eps_t ~ N(0,1).

    Parameters
    ----------
    phi : list of float
        AR coefficients [phi_1, phi_2, ...].
    sigma : float
        Noise std.
    burn_in : int
        Number of initial samples to discard.
    """

    name = "AR"

    def __init__(self, phi: list, sigma: float = 1.0, burn_in: int = 100):
        self.phi = list(phi)
        self.sigma = float(sigma)
        self.burn_in = int(burn_in)

    def sample(self, n: int, T: int, rng: np.random.Generator):
        # ArmaProcess expects ar = [1, -phi_1, -phi_2, ...], ma = [1]
        ar_poly = np.r_[1.0, -np.array(self.phi)]
        ma_poly = np.array([1.0])
        proc = ArmaProcess(ar_poly, ma_poly)

        out = np.empty((n, T, 1), dtype=np.float64)
        for i in range(n):
            series = proc.generate_sample(
                nsample=T + self.burn_in,
                scale=self.sigma,
                distrvs=rng.standard_normal,
            )
            out[i, :, 0] = series[self.burn_in:]

        return out, {
            "generator": self.name,
            "params": {"phi": self.phi, "sigma": self.sigma, "burn_in": self.burn_in},
        }

    def bayes_optimum(self):
        """Yule-Walker recursive h-step forecast.

        Returns a callable f(context, horizon) where:
        - context: np.ndarray shape (n, t, 1)
        - horizon: int
        Returns np.ndarray shape (n, horizon, 1).

        Recursion: y_hat_{t+h} = sum_i phi_i * y_hat_{t+h-i}
        where y_hat_{t+k} = context[-k] if k <= 0.
        """
        phi = self.phi

        def predictor(context: np.ndarray, horizon: int) -> np.ndarray:
            # context shape: (n, t, 1)
            n = context.shape[0]
            result = np.empty((n, horizon, 1), dtype=np.float64)
            for i in range(n):
                ctx_1d = context[i, :, 0]  # shape (t,)
                preds = _ar_forecast(ctx_1d, phi, horizon)
                result[i, :, 0] = preds
            return result

        return predictor


class MA(Generator):
    """y_t = eps_t + sum_i theta_i * eps_{t-i}

    Parameters
    ----------
    theta : list of float
        MA coefficients [theta_1, theta_2, ...].
    sigma : float
        Noise std.
    burn_in : int
        Number of initial samples to discard.
    """

    name = "MA"

    def __init__(self, theta: list, sigma: float = 1.0, burn_in: int = 100):
        self.theta = list(theta)
        self.sigma = float(sigma)
        self.burn_in = int(burn_in)

    def sample(self, n: int, T: int, rng: np.random.Generator):
        # ArmaProcess expects ar = [1], ma = [1, theta_1, theta_2, ...]
        ar_poly = np.array([1.0])
        ma_poly = np.r_[1.0, np.array(self.theta)]
        proc = ArmaProcess(ar_poly, ma_poly)

        out = np.empty((n, T, 1), dtype=np.float64)
        for i in range(n):
            series = proc.generate_sample(
                nsample=T + self.burn_in,
                scale=self.sigma,
                distrvs=rng.standard_normal,
            )
            out[i, :, 0] = series[self.burn_in:]

        return out, {
            "generator": self.name,
            "params": {"theta": self.theta, "sigma": self.sigma, "burn_in": self.burn_in},
        }


class ARMA(Generator):
    """Combined AR and MA process.

    Parameters
    ----------
    phi : list of float
        AR coefficients [phi_1, phi_2, ...].
    theta : list of float
        MA coefficients [theta_1, theta_2, ...].
    sigma : float
        Noise std.
    burn_in : int
        Number of initial samples to discard.
    """

    name = "ARMA"

    def __init__(self, phi: list, theta: list, sigma: float = 1.0, burn_in: int = 100):
        self.phi = list(phi)
        self.theta = list(theta)
        self.sigma = float(sigma)
        self.burn_in = int(burn_in)

    def sample(self, n: int, T: int, rng: np.random.Generator):
        ar_poly = np.r_[1.0, -np.array(self.phi)]
        ma_poly = np.r_[1.0, np.array(self.theta)]
        proc = ArmaProcess(ar_poly, ma_poly)

        out = np.empty((n, T, 1), dtype=np.float64)
        for i in range(n):
            series = proc.generate_sample(
                nsample=T + self.burn_in,
                scale=self.sigma,
                distrvs=rng.standard_normal,
            )
            out[i, :, 0] = series[self.burn_in:]

        return out, {
            "generator": self.name,
            "params": {
                "phi": self.phi,
                "theta": self.theta,
                "sigma": self.sigma,
                "burn_in": self.burn_in,
            },
        }


class SARIMA(Generator):
    """Seasonal ARIMA using statsmodels ArmaProcess for the MA representation.

    The full AR and MA polynomials are constructed from the seasonal orders by
    multiplying the non-seasonal and seasonal component polynomials together.
    Differencing orders ``d`` and ``D`` are ignored for generation (only the
    ARMA part is sampled).

    Parameters
    ----------
    order : tuple (p, d, q)
        Non-seasonal order.  ``d`` is ignored during generation.
    seasonal_order : tuple (P, D, Q, s)
        Seasonal order.  ``D`` is ignored during generation.
    sigma : float
        Noise std.
    burn_in : int
        Number of initial samples to discard.
    """

    name = "SARIMA"

    def __init__(
        self,
        order: tuple,
        seasonal_order: tuple,
        sigma: float = 1.0,
        burn_in: int = 100,
    ):
        self.order = tuple(order)
        self.seasonal_order = tuple(seasonal_order)
        self.sigma = float(sigma)
        self.burn_in = int(burn_in)

    @staticmethod
    def _build_polynomials(order: tuple, seasonal_order: tuple):
        """Construct full AR and MA lag polynomials from SARIMA orders.

        Returns ar_poly, ma_poly in the ArmaProcess convention:
            ar_poly = [1, -ar_1, -ar_2, ...]
            ma_poly = [1,  ma_1,  ma_2, ...]
        """
        p, _d, q = order
        P, _D, Q, s = seasonal_order

        # Non-seasonal AR polynomial: [1, -1, 0, ..., 0] for each lag
        # Represented as coefficient array with lag index as position.
        ar_ns = np.zeros(p + 1)
        ar_ns[0] = 1.0
        for i in range(1, p + 1):
            ar_ns[i] = -1.0  # unit coefficients; user can subclass for custom phi

        # Actually, for a SARIMA generator we don't expose individual AR/MA
        # coefficients — we build unit-coefficient polynomials.  The class is
        # primarily structural: it shows *how* to combine seasonal and
        # non-seasonal polynomials.
        #
        # Non-seasonal AR: phi(B) = 1 - B - B^2 - ... - B^p  →
        #   ar_ns[k] = -1 for k=1..p  (already set above)
        #
        # Seasonal AR: Phi(B^s) = 1 - B^s - B^{2s} - ... - B^{Ps}
        ar_s = np.zeros(P * s + 1)
        ar_s[0] = 1.0
        for i in range(1, P + 1):
            ar_s[i * s] = -1.0

        # Non-seasonal MA: theta(B) = 1 + B + B^2 + ... + B^q
        ma_ns = np.zeros(q + 1)
        ma_ns[0] = 1.0
        for i in range(1, q + 1):
            ma_ns[i] = 1.0

        # Seasonal MA: Theta(B^s) = 1 + B^s + B^{2s} + ... + B^{Qs}
        ma_s = np.zeros(Q * s + 1)
        ma_s[0] = 1.0
        for i in range(1, Q + 1):
            ma_s[i * s] = 1.0

        # Multiply non-seasonal × seasonal component polynomials
        ar_poly = np.polymul(ar_ns, ar_s)
        ma_poly = np.polymul(ma_ns, ma_s)

        return ar_poly, ma_poly

    def sample(self, n: int, T: int, rng: np.random.Generator):
        ar_poly, ma_poly = self._build_polynomials(self.order, self.seasonal_order)
        proc = ArmaProcess(ar_poly, ma_poly)

        out = np.empty((n, T, 1), dtype=np.float64)
        for i in range(n):
            series = proc.generate_sample(
                nsample=T + self.burn_in,
                scale=self.sigma,
                distrvs=rng.standard_normal,
            )
            out[i, :, 0] = series[self.burn_in:]

        return out, {
            "generator": self.name,
            "params": {
                "order": self.order,
                "seasonal_order": self.seasonal_order,
                "sigma": self.sigma,
                "burn_in": self.burn_in,
            },
        }


class RandomWalk(Generator):
    """Random walk: y_t = y_{t-1} + sigma * eps_t,  eps_t ~ N(0,1).

    Parameters
    ----------
    sigma : float
        Step size standard deviation.
    """

    name = "RandomWalk"

    def __init__(self, sigma: float = 1.0):
        self.sigma = float(sigma)

    def sample(self, n: int, T: int, rng: np.random.Generator):
        steps = rng.standard_normal((n, T)) * self.sigma
        data = np.cumsum(steps, axis=1)
        data = data[:, :, np.newaxis]  # (n, T, 1)
        return data, {
            "generator": self.name,
            "params": {"sigma": self.sigma},
        }


class GARCH(Generator):
    """GARCH(1,1) process: sigma2_t = omega + alpha * r_{t-1}^2 + beta * sigma2_{t-1}.

    Returns the *returns* series r_t (not the variance).

    Parameters
    ----------
    omega : float
        Constant variance term.
    alpha : float
        ARCH coefficient.
    beta : float
        GARCH coefficient.
    burn_in : int
        Samples to discard for initialization.
    """

    name = "GARCH"

    def __init__(self, omega: float = 0.1, alpha: float = 0.2, beta: float = 0.7, burn_in: int = 100):
        if alpha + beta >= 1.0:
            raise ValueError("alpha + beta must be < 1 for stationarity")
        self.omega = float(omega)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.burn_in = int(burn_in)

    def sample(self, n: int, T: int, rng: np.random.Generator):
        total = T + self.burn_in
        out = np.empty((n, T, 1), dtype=np.float64)

        for i in range(n):
            returns = np.zeros(total)
            sigma2 = np.zeros(total)
            sigma2[0] = self.omega / (1 - self.alpha - self.beta)

            eps = rng.standard_normal(total)
            for t in range(1, total):
                returns[t] = np.sqrt(sigma2[t - 1]) * eps[t]
                sigma2[t] = self.omega + self.alpha * returns[t - 1] ** 2 + self.beta * sigma2[t - 1]

            out[i, :, 0] = returns[self.burn_in:]

        return out, {
            "generator": self.name,
            "params": {
                "omega": self.omega,
                "alpha": self.alpha,
                "beta": self.beta,
                "burn_in": self.burn_in,
            },
        }
