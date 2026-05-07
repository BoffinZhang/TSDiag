"""Error decomposition for time-series forecasting models."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import numpy as np

from tsdiag.core import Generator
from tsdiag.diagnose.oracle import get_oracle, monte_carlo_oracle_mse


@dataclass
class ErrorDecomposition:
    """Decomposed forecasting error for a given training set size N.

    Attributes
    ----------
    irreducible : float
        :math:`L^*` — Bayes / noise-floor MSE.  This is the minimum
        achievable MSE regardless of the learning algorithm.
    approximation : float
        :math:`L_{\\text{approx}}` — gap between the best model in the
        hypothesis class and the Bayes optimum.
    estimation : float
        :math:`L_{\\text{est}}(N)` — excess error due to finite training data.
    optimization : float
        :math:`L_{\\text{opt}}(N)` — std of MSE across random seeds (captures
        non-determinism in training / initialisation).
    total : float
        :math:`L_{\\text{total}}(N)` — empirically measured mean MSE.
    """

    irreducible: float
    approximation: float
    estimation: float
    optimization: float
    total: float


def decompose_errors(
    train_fn: Callable[[np.ndarray, np.ndarray, int], Any],
    eval_fn: Callable[[Any, np.ndarray], float],
    generator: Generator,
    horizon: int,
    n_grid: list[int],
    n_seeds: int = 5,
    rng: Optional[np.random.Generator] = None,
) -> Dict[int, ErrorDecomposition]:
    """Decompose forecasting errors into irreducible, approximation, estimation, optimisation.

    Parameters
    ----------
    train_fn : callable
        ``train_fn(X_train, y_train, seed) -> model``

        * ``X_train``: context array of shape ``(N, context_len, C)``
        * ``y_train``: target array of shape ``(N, horizon, C)``
        * ``seed``: int used to seed the training algorithm
    eval_fn : callable
        ``eval_fn(model, X_test) -> float`` — returns scalar MSE on the test set.
    generator : Generator
        The synthetic data generator.
    horizon : int
        Forecast horizon.
    n_grid : list of int
        Training set sizes to evaluate, e.g. ``[100, 1000, 10000]``.
    n_seeds : int
        Number of independent training seeds per N.
    rng : np.random.Generator, optional
        Seeded RNG.

    Returns
    -------
    dict[int, ErrorDecomposition]
        One decomposition per training set size.

    Notes
    -----
    Decomposition logic
    ~~~~~~~~~~~~~~~~~~~
    For each N in ``n_grid``:

    * Train ``n_seeds`` models.
    * ``L_total(N)`` = mean MSE across seeds.
    * ``L_opt(N)``   = std of MSE across seeds.
    * Fit power law  :math:`L(N) \\approx a N^{-b} + L_\\infty` to extrapolate
      ``L_infty`` (asymptotic MSE with infinite data).
    * ``L_irreducible`` from ``generator.bayes_optimum()`` or MC oracle.
    * ``L_approx = L_infty - L_irreducible - mean(L_opt)``
    * ``L_est(N) = L_total(N) - L_infty - L_opt(N)``

    References
    ----------
    Bousquet & Elisseeff (2002); Bottou & Bousquet (2008).
    """
    if rng is None:
        rng = np.random.default_rng(0)

    # ---------- determine context length -----------------------------------------------
    context_len = 2 * horizon

    # ---------- generate a fixed test set of 2000 series --------------------------------
    n_test = 2_000
    T_total = context_len + horizon
    x_test, _ = generator.sample(n=n_test, T=T_total, rng=np.random.default_rng(999))
    X_test = x_test[:, :context_len, :]  # (n_test, context_len, C)
    # y_test not used by eval_fn for MSE; eval_fn receives model + X_test and computes MSE
    # internally (convention: eval_fn computes forecast MSE on the test continuation)
    # We store the full test series so callers can implement eval_fn
    _y_test = x_test[:, context_len:, :]

    # ---------- train and evaluate across N and seeds -----------------------------------
    results_by_n: dict[int, list[float]] = {}
    for N in n_grid:
        mselist = []
        for seed in range(n_seeds):
            rng_train = np.random.default_rng(seed * 1000 + N)
            x_tr, _ = generator.sample(n=N, T=T_total, rng=rng_train)
            X_tr = x_tr[:, :context_len, :]
            y_tr = x_tr[:, context_len:, :]
            model = train_fn(X_tr, y_tr, seed)
            mse = eval_fn(model, X_test)
            mselist.append(mse)
        results_by_n[N] = mselist

    # ---------- irreducible error -------------------------------------------------------
    oracle = get_oracle(generator)
    if oracle is not None:
        # Use oracle on test set
        forecast = oracle(X_test, horizon)
        L_star = float(np.mean((forecast - _y_test) ** 2))
    else:
        L_star = monte_carlo_oracle_mse(
            generator,
            horizon=horizon,
            n_samples=5_000,
            rng=np.random.default_rng(12345),
            context_length=context_len,
        )

    # ---------- extrapolate L_infty via power-law fit -----------------------------------
    Ns = np.array(n_grid, dtype=float)
    means = np.array([np.mean(results_by_n[N]) for N in n_grid])
    stds = np.array([np.std(results_by_n[N]) for N in n_grid])

    L_infty = _extrapolate_l_infty(Ns, means)

    # ---------- per-N decomposition -----------------------------------------------------
    decompositions: dict[int, ErrorDecomposition] = {}
    for idx, N in enumerate(n_grid):
        L_total_N = float(means[idx])
        L_opt_N = float(stds[idx])
        L_approx = float(max(L_infty - L_star - np.mean(stds), 0.0))
        L_est_N = float(max(L_total_N - L_infty - L_opt_N, 0.0))
        decompositions[N] = ErrorDecomposition(
            irreducible=L_star,
            approximation=L_approx,
            estimation=L_est_N,
            optimization=L_opt_N,
            total=L_total_N,
        )

    return decompositions


def _extrapolate_l_infty(Ns: np.ndarray, means: np.ndarray) -> float:
    """Extrapolate asymptotic loss L_infty by fitting power law L(N) = a*N^{-b} + L_inf.

    Falls back to the minimum observed mean when the fit fails.
    """
    if len(Ns) < 2:
        return float(means.min())

    # Log-linear fit: log(L - L_min_candidate) ≈ log(a) - b*log(N)
    # We sweep L_infty candidates and pick the best-fitting one.
    L_min = float(means.min())
    best = L_min

    try:
        from scipy.optimize import curve_fit

        def _power_law(N_arr, a, b, L_inf):
            return a * N_arr ** (-b) + L_inf

        p0 = [means[0] - L_min + 1e-6, 0.5, L_min * 0.8]
        bounds = ([0, 1e-4, 0], [np.inf, 2.0, float(L_min) + 1e-3])
        popt, _ = curve_fit(_power_law, Ns, means, p0=p0, bounds=bounds, maxfev=5000)
        best = float(popt[2])
    except Exception:
        pass

    return best
