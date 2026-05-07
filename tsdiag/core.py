"""Core abstractions for TSDiag: Generator, Transform, and composition operators."""
from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import numpy as np

ArrayMeta = Tuple[np.ndarray, dict]


def _spawn(rng: np.random.Generator, k: int):
    """Spawn k independent child RNG streams from *rng*.

    Uses ``rng.spawn`` if available (NumPy >= 1.25); otherwise falls back to
    extracting ``SeedSequence`` children and creating new ``default_rng`` instances.
    """
    if hasattr(rng, "spawn"):
        return rng.spawn(k)
    # Fallback: derive child seeds deterministically from the bit-generator state.
    bg = rng.bit_generator
    if hasattr(bg, "seed_seq"):
        children = bg.seed_seq.spawn(k)
        return [np.random.default_rng(s) for s in children]
    # Last-resort: use random integers from *rng* as seeds.
    seeds = rng.integers(0, 2**31, size=k)
    return [np.random.default_rng(int(s)) for s in seeds]


class Generator:
    """Base class for all synthetic time-series generators.

    Subclasses must override :meth:`sample`.

    Data shape contract
    -------------------
    Every ``sample()`` call returns an array of shape ``(n, T, C)`` where

    * ``n`` – batch size (number of independent series),
    * ``T`` – number of time steps,
    * ``C`` – number of channels (use ``C=1`` for univariate; **never** squeeze).

    Composition operators
    ---------------------
    ``a + b``   – element-wise sum  (:class:`Sum`)
    ``a * b``   – element-wise product / modulation (:class:`Product`)
    ``a >> t``  – pipe through transform (:class:`Pipe`)
    """

    name: str = "Generator"

    def sample(self, n: int, T: int, rng: np.random.Generator) -> ArrayMeta:
        """Generate a batch of synthetic time series.

        Parameters
        ----------
        n : int
            Number of independent series to generate.
        T : int
            Length of each series (number of time steps).
        rng : np.random.Generator
            Seeded random number generator. **Never** use global numpy state.

        Returns
        -------
        data : np.ndarray, shape (n, T, C)
            Generated series. Univariate has ``C=1``.
        metadata : dict
            Must contain at minimum:

            * ``'generator'``: ``self.name``
            * ``'params'``: dict of constructor arguments
        """
        raise NotImplementedError

    def __add__(self, other: "Generator") -> "Generator":
        return Sum(self, other)

    def __mul__(self, other: "Generator") -> "Generator":
        return Product(self, other)

    def __rshift__(self, transform: "Transform") -> "Generator":
        return Pipe(self, transform)

    def bayes_optimum(self) -> Optional[Callable[[np.ndarray, int], np.ndarray]]:
        """Return the analytic Bayes-optimal predictor, if one exists.

        Returns
        -------
        predictor : callable or None
            ``f(context: np.ndarray of shape (n, t, C), horizon: int)``
            returns ``np.ndarray`` of shape ``(n, horizon, C)`` — the
            optimal mean forecast.  Returns ``None`` when no analytic form
            is available.
        """
        return None


class Transform(Generator):
    """A callable that maps an existing array to a new array.

    ``Transform`` inherits from ``Generator`` so it can appear in
    composition chains.  Subclasses must implement :meth:`__call__`.

    When used standalone (``transform.sample(...)``), the transform
    must raise ``NotImplementedError`` or provide an explicit upstream.
    """

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Apply the transform to *x*.

        Parameters
        ----------
        x : np.ndarray, shape (n, T, C)
            Input array.
        rng : np.random.Generator
            Seeded RNG for stochastic transforms.

        Returns
        -------
        np.ndarray, shape (n, T, C)
        """
        raise NotImplementedError


class Sum(Generator):
    """Element-wise sum of two generators' outputs.

    Both generators must produce arrays of compatible shapes.

    Parameters
    ----------
    a, b : Generator
        The two generators to sum.
    """

    name = "Sum"

    def __init__(self, a: Generator, b: Generator):
        self.a = a
        self.b = b

    def sample(self, n: int, T: int, rng: np.random.Generator) -> ArrayMeta:
        rng_a, rng_b = _spawn(rng, 2)
        xa, ma = self.a.sample(n, T, rng_a)
        xb, mb = self.b.sample(n, T, rng_b)
        return xa + xb, {
            "generator": self.name,
            "params": {},
            "components": [ma, mb],
        }


class Product(Generator):
    """Element-wise product (modulation) of two generators' outputs.

    Parameters
    ----------
    a, b : Generator
        The two generators whose outputs are multiplied element-wise.
    """

    name = "Product"

    def __init__(self, a: Generator, b: Generator):
        self.a = a
        self.b = b

    def sample(self, n: int, T: int, rng: np.random.Generator) -> ArrayMeta:
        rng_a, rng_b = _spawn(rng, 2)
        xa, ma = self.a.sample(n, T, rng_a)
        xb, mb = self.b.sample(n, T, rng_b)
        return xa * xb, {
            "generator": self.name,
            "params": {},
            "components": [ma, mb],
        }


class Pipe(Generator):
    """Apply a :class:`Transform` to the output of an upstream :class:`Generator`.

    Parameters
    ----------
    upstream : Generator
        The generator that produces the raw signal.
    transform : Transform
        The transform applied to the upstream signal.
    """

    name = "Pipe"

    def __init__(self, upstream: Generator, transform: "Transform"):
        self.upstream = upstream
        self.transform = transform

    def sample(self, n: int, T: int, rng: np.random.Generator) -> ArrayMeta:
        rng_u, rng_t = _spawn(rng, 2)
        x, m = self.upstream.sample(n, T, rng_u)
        x = self.transform(x, rng_t)
        return x, {
            "generator": self.name,
            "params": {},
            "upstream": m,
            "transform": getattr(self.transform, "name", "Transform"),
        }
