"""Catch22 feature extraction for time series."""
from __future__ import annotations

import numpy as np


def catch22_features(x: np.ndarray) -> np.ndarray:
    """Compute the 22 catch22 features for each (series, channel).

    Parameters
    ----------
    x : np.ndarray
        Input array.  Accepted shapes:

        * ``(T,)`` — single univariate series.
        * ``(n, T)`` — batch of n univariate series.
        * ``(n, T, C)`` — batch of n multivariate series with C channels.

    Returns
    -------
    np.ndarray
        Feature array.  Shape matches input batch dimensions with the last
        dimension replaced by 22:

        * ``(T,)`` input → ``(22,)``
        * ``(n, T)`` input → ``(n, 22)``
        * ``(n, T, C)`` input → ``(n, C, 22)``

    Notes
    -----
    Wraps :func:`pycatch22.catch22_all`.  Features are deterministic and
    depend only on the input data.

    References
    ----------
    Lubba et al. (2019). catch22: CAnonical Time-series CHaracteristics.
    *Data Mining and Knowledge Discovery*, 33(6), 1821–1852.
    """
    try:
        import pycatch22
    except ImportError as e:
        raise ImportError(
            "pycatch22 is required for catch22_features. Install with: pip install pycatch22"
        ) from e

    original_ndim = x.ndim

    if x.ndim == 1:
        # Single series
        result_dict = pycatch22.catch22_all(x.tolist())
        return np.array(result_dict["values"])

    if x.ndim == 2:
        # Batch of univariate series: (n, T)
        n = x.shape[0]
        feats = np.empty((n, 22))
        for i in range(n):
            result_dict = pycatch22.catch22_all(x[i].tolist())
            feats[i] = result_dict["values"]
        return feats

    if x.ndim == 3:
        # (n, T, C)
        n, T, C = x.shape
        feats = np.empty((n, C, 22))
        for i in range(n):
            for c in range(C):
                result_dict = pycatch22.catch22_all(x[i, :, c].tolist())
                feats[i, c] = result_dict["values"]
        return feats

    raise ValueError(f"x must have 1, 2, or 3 dimensions; got {x.ndim}")
