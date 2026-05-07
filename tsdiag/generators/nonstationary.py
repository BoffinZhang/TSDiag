"""Non-stationary generators: ChangePoint and RegimeSwitching."""
from __future__ import annotations

from typing import Callable

import numpy as np

from tsdiag.core import Generator, _spawn


class ChangePoint(Generator):
    """Switch generator parameters at specified change times.

    Parameters
    ----------
    base_factory : Callable
        A callable that accepts **kwargs and returns a Generator.
        E.g. ``lambda **kw: AR(**kw)``
    change_times : list[float]
        Relative time fractions in (0, 1) where regime changes occur.
        E.g. [0.3, 0.7] means 3 regimes: [0, 0.3T), [0.3T, 0.7T), [0.7T, T).
    param_changes : list[dict]
        Length K+1 list of kwargs for base_factory, one per regime
        (K = len(change_times)).
    """

    name = "ChangePoint"

    def __init__(
        self,
        base_factory: Callable,
        change_times: list,
        param_changes: list,
    ):
        self.base_factory = base_factory
        self.change_times = list(change_times)
        self.param_changes = list(param_changes)

        n_regimes = len(self.change_times) + 1
        if len(self.param_changes) != n_regimes:
            raise ValueError(
                f"param_changes must have length len(change_times)+1={n_regimes}, "
                f"got {len(self.param_changes)}."
            )

    def sample(self, n: int, T: int, rng: np.random.Generator):
        # Build boundary indices: 0, floor(f*T), ..., T
        fractions = self.change_times
        boundaries = [0] + [int(round(f * T)) for f in fractions] + [T]
        # Clamp and deduplicate adjacent boundaries to get valid segments
        segments = []
        for seg_idx in range(len(self.param_changes)):
            start = boundaries[seg_idx]
            end = boundaries[seg_idx + 1]
            seg_len = end - start
            if seg_len > 0:
                segments.append((seg_idx, start, end, seg_len))

        n_segments = len(segments)
        # Spawn one rng per segment
        child_rngs = _spawn(rng, n_segments)

        # Build output array
        data = np.empty((n, T, 1), dtype=np.float64)

        for rng_idx, (seg_idx, start, end, seg_len) in enumerate(segments):
            gen = self.base_factory(**self.param_changes[seg_idx])
            seg_data, _ = gen.sample(n=n, T=seg_len, rng=child_rngs[rng_idx])
            # seg_data shape: (n, seg_len, C); we take all channels but store into data
            C = seg_data.shape[2]
            if data.shape[2] != C:
                # Re-allocate if C > 1 (first segment defines channel count)
                data = np.empty((n, T, C), dtype=np.float64)
            data[:, start:end, :] = seg_data

        return data, {
            "generator": self.name,
            "params": {
                "change_times": self.change_times,
                "param_changes": self.param_changes,
            },
        }


class RegimeSwitching(Generator):
    """Hidden Markov regime switching.

    At each time step, the hidden state transitions according to a Markov chain.
    Each state emits values from the corresponding generator (1 step at a time).

    Parameters
    ----------
    regime_generators : list[Generator]
        One generator per regime.
    transition_matrix : np.ndarray, shape (K, K)
        Row-stochastic transition matrix.
    initial_dist : np.ndarray or None
        Initial state distribution. If None, use stationary distribution.
    """

    name = "RegimeSwitching"

    def __init__(
        self,
        regime_generators: list,
        transition_matrix: np.ndarray,
        initial_dist=None,
    ):
        self.regime_generators = list(regime_generators)
        self.transition_matrix = np.array(transition_matrix, dtype=np.float64)
        K = len(self.regime_generators)

        if self.transition_matrix.shape != (K, K):
            raise ValueError(
                f"transition_matrix must be ({K}, {K}), "
                f"got {self.transition_matrix.shape}."
            )

        if initial_dist is None:
            self.initial_dist = self._stationary_dist(self.transition_matrix)
        else:
            self.initial_dist = np.array(initial_dist, dtype=np.float64)

    @staticmethod
    def _stationary_dist(P: np.ndarray) -> np.ndarray:
        """Compute the stationary distribution of a row-stochastic matrix P.

        Solve pi @ P = pi  subject to sum(pi) = 1.
        Uses the left eigenvector corresponding to eigenvalue 1.
        """
        K = P.shape[0]
        # Left eigenvectors of P are right eigenvectors of P.T
        eigenvalues, eigenvectors = np.linalg.eig(P.T)
        # Find the eigenvector for eigenvalue closest to 1
        idx = np.argmin(np.abs(eigenvalues - 1.0))
        pi = eigenvectors[:, idx].real
        pi = np.abs(pi)  # ensure non-negative
        pi /= pi.sum()
        return pi

    def _simulate_markov_chain(
        self, n: int, T: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Simulate Markov chain trajectories.

        Returns
        -------
        states : np.ndarray, shape (n, T), dtype int
        """
        K = len(self.regime_generators)
        states = np.empty((n, T), dtype=np.intp)

        # Sample initial states
        states[:, 0] = rng.choice(K, size=n, p=self.initial_dist)

        # Precompute cumulative transition matrix for fast inverse CDF sampling
        cdf = np.cumsum(self.transition_matrix, axis=1)  # (K, K)

        # Simulate transitions using uniform draws
        u = rng.random((n, T - 1))  # (n, T-1) uniform draws
        for t in range(1, T):
            prev = states[:, t - 1]  # (n,) current state indices
            # For each series, compare u[:, t-1] against cdf[prev, :]
            # cdf[prev] has shape (n, K)
            row_cdf = cdf[prev, :]  # (n, K)
            # next state = first column index where u < cdf
            states[:, t] = (u[:, t - 1, np.newaxis] >= row_cdf).sum(axis=1)
            # Clip to [0, K-1] for numerical safety
            states[:, t] = np.clip(states[:, t], 0, K - 1)

        return states

    def sample(self, n: int, T: int, rng: np.random.Generator):
        K = len(self.regime_generators)

        # Spawn rngs: one for chain simulation, one per regime generator
        child_rngs = _spawn(rng, 1 + K)
        rng_chain = child_rngs[0]
        rng_regimes = child_rngs[1:]

        # Step 1: Generate regime sequences for all n series: shape (n, T)
        states = self._simulate_markov_chain(n, T, rng_chain)

        # Step 2: For each regime k, generate a full (n, T, C) array
        regime_data = []
        for k, gen in enumerate(self.regime_generators):
            x_k, _ = gen.sample(n=n, T=T, rng=rng_regimes[k])
            regime_data.append(x_k)  # each: (n, T, C)

        C = regime_data[0].shape[2]
        data = np.empty((n, T, C), dtype=np.float64)

        # Step 3: Select x[i, t, :] = regime_data[k][i, t, :] where states[i, t] == k
        for k in range(K):
            mask = (states == k)  # (n, T) boolean
            # Expand mask to (n, T, C) for assignment
            data[mask] = regime_data[k][mask]

        return data, {
            "generator": self.name,
            "params": {
                "transition_matrix": self.transition_matrix.tolist(),
                "initial_dist": self.initial_dist.tolist(),
            },
        }
