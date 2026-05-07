"""Private dummy generators used only for testing."""
from __future__ import annotations

import numpy as np

from tsdiag.core import Generator


class WhiteNoise(Generator):
    """i.i.d. Gaussian generator for testing.

    Parameters
    ----------
    sigma : float
        Standard deviation of each sample.
    """

    name = "WhiteNoise"

    def __init__(self, sigma: float = 1.0):
        self.sigma = sigma

    def sample(self, n: int, T: int, rng: np.random.Generator):
        data = rng.standard_normal((n, T, 1)) * self.sigma
        return data, {
            "generator": self.name,
            "params": {"sigma": self.sigma},
        }
