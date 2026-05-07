"""
Generate TSDiag benchmark datasets for HuggingFace upload.

Each of the 8 generator families contains multiple representative processes,
resulting in a total of 18 generators. Data is saved as Parquet + NumPy
with fixed random seeds for full reproducibility.

Directory structure:
  dataset/
    dataset_info.json
    F1_AR1/          (Family 1: Linear Autoregressive)
    F1_ARFIMA/
    F2_OU/           (Family 2: SDE)
    F2_GBM/
    F3_fBm/          (Family 3: Long Memory)
    F4_LogisticMap/   (Family 4: Chaos)
    F4_MackeyGlass/
    F5_GP_RBF/        (Family 5: Gaussian Process)
    F5_GP_Matern/
    F5_GP_Periodic/
    F6_ChangePoint/   (Family 6: Non-stationary)
    F6_RegimeSwitching/
    F7_Fourier/       (Family 7: Trend + Seasonality)
    F7_Polynomial/
    F8_VAR/           (Family 8: Multivariate Causal)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from functools import partial

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from tsdiag.generators import (
    AR, ARFIMA,
    OrnsteinUhlenbeck, GeometricBrownianMotion,
    FractionalBrownianMotion,
    LogisticMap, MackeyGlass,
    GPGenerator, KernelSynth,
    Fourier, Polynomial,
)
from tsdiag.generators.nonstationary import ChangePoint, RegimeSwitching
from tsdiag.generators.multivariate import VAR
from tsdiag.generators.gp_kernel import (
    rbf_kernel, matern_kernel, periodic_kernel,
)

# ─── Configuration ───────────────────────────────────────────────────────────
SEED_TRAIN = 42
SEED_TEST = 9999
CONTEXT_LEN = 192
HORIZON = 96
T_TOTAL = CONTEXT_LEN + HORIZON  # 288 time steps per sample

N_TRAIN = 10000   # training samples per generator
N_TEST = 500      # test samples per generator

OUTPUT_DIR = Path("dataset")


# ─── Generator definitions (8 families, 18 processes total) ──────────────────

def make_generators() -> dict:
    """Return ordered dict: key = directory name, value = generator instance."""
    generators = {}

    # ── F1: Linear Autoregressive ──
    generators["F1_AR1"] = AR(phi=[0.7], sigma=1.0)
    generators["F1_ARFIMA"] = ARFIMA(d=0.3, sigma=1.0)

    # ── F2: Continuous-time SDE ──
    generators["F2_OU"] = OrnsteinUhlenbeck(theta=1.0, mu=0.0, sigma=1.0, dt=0.01)
    generators["F2_GBM"] = GeometricBrownianMotion(mu=0.05, sigma=0.2, dt=0.01, x0=1.0)

    # ── F3: Long Memory ──
    generators["F3_fBm"] = FractionalBrownianMotion(hurst=0.8)

    # ── F4: Deterministic Chaos ──
    generators["F4_LogisticMap"] = LogisticMap(r=3.9)
    generators["F4_MackeyGlass"] = MackeyGlass(beta=0.2, gamma=0.1, tau=17, n=10, dt=0.1)

    # ── F5: Gaussian Process (composite kernels) ──
    generators["F5_GP_RBF"] = GPGenerator(
        kernel_factory=partial(rbf_kernel, length_scale=0.3, variance=1.0)
    )
    generators["F5_GP_Matern"] = GPGenerator(
        kernel_factory=partial(matern_kernel, length_scale=0.3, nu=1.5, variance=1.0)
    )
    generators["F5_GP_Periodic"] = GPGenerator(
        kernel_factory=partial(periodic_kernel, length_scale=0.5, period=0.25, variance=1.0)
    )

    # ── F6: Non-stationary / State-switching ──
    generators["F6_ChangePoint"] = ChangePoint(
        base_factory=lambda **kw: AR(**kw),
        change_times=[0.5],
        param_changes=[
            {"phi": [0.3], "sigma": 1.0},
            {"phi": [0.9], "sigma": 1.0},
        ],
    )
    generators["F6_RegimeSwitching"] = RegimeSwitching(
        regime_generators=[
            AR(phi=[0.3], sigma=1.0),
            AR(phi=[0.9], sigma=0.5),
        ],
        transition_matrix=np.array([
            [0.98, 0.02],
            [0.05, 0.95],
        ]),
    )

    # ── F7: Parametric Trend + Seasonality (deterministic, L*=0) ──
    generators["F7_Fourier"] = Fourier(
        amplitudes=[1.0, 0.5, 0.25],
        period=48,
        phase=(0, 2 * np.pi),
    )
    generators["F7_Polynomial"] = Polynomial(
        coeffs=[0.0, -0.5, 1.5, -0.8],  # degree 3: a + bt + ct^2 + dt^3
    )

    # ── F8: Multivariate Causal (VAR) ──
    # 3-dimensional VAR(1) with a sparse causal structure
    A = np.array([
        [0.5, 0.3, 0.0],
        [0.0, 0.6, 0.2],
        [0.1, 0.0, 0.4],
    ])
    generators["F8_VAR"] = VAR(
        A_list=[A],
        sigma=np.eye(3) * 0.5,
    )

    return generators


# ─── Metadata for each generator ─────────────────────────────────────────────

GENERATOR_METADATA = {
    "F1_AR1": {
        "family": "F1: Linear Autoregressive",
        "process": "AR(1)",
        "params": {"phi": 0.7, "sigma": 1.0},
        "oracle_method": "Yule-Walker analytic h-step variance",
        "description": "First-order autoregressive process. Represents stationary linear temporal dependence.",
        "L_star_type": "analytic",
    },
    "F1_ARFIMA": {
        "family": "F1: Linear Autoregressive",
        "process": "ARFIMA(0, 0.3, 0)",
        "params": {"d": 0.3, "sigma": 1.0},
        "oracle_method": "Yule-Walker analytic (fractional differencing coefficients)",
        "description": "Autoregressive fractionally integrated moving average. Bridges short-memory AR and long-memory processes.",
        "L_star_type": "analytic",
    },
    "F2_OU": {
        "family": "F2: Stochastic Differential Equation",
        "process": "Ornstein-Uhlenbeck",
        "params": {"theta": 1.0, "mu": 0.0, "sigma": 1.0, "dt": 0.01},
        "oracle_method": "Transition density conditional variance",
        "description": "Mean-reverting continuous-time process. Discretized via Euler-Maruyama.",
        "L_star_type": "analytic",
    },
    "F2_GBM": {
        "family": "F2: Stochastic Differential Equation",
        "process": "Geometric Brownian Motion",
        "params": {"mu": 0.05, "sigma": 0.2, "dt": 0.01, "x0": 1.0},
        "oracle_method": "Log-normal transition density",
        "description": "Multiplicative stochastic process (dX = mu*X*dt + sigma*X*dW). Standard model for asset prices.",
        "L_star_type": "analytic",
    },
    "F3_fBm": {
        "family": "F3: Long Memory",
        "process": "Fractional Brownian Motion",
        "params": {"hurst": 0.8},
        "oracle_method": "Monte Carlo conditional expectation (M=5000)",
        "description": "Self-similar Gaussian process with long-range dependence (H=0.8). Generated via Davies-Harte FFT.",
        "L_star_type": "monte_carlo",
    },
    "F4_LogisticMap": {
        "family": "F4: Deterministic Chaos",
        "process": "Logistic Map",
        "params": {"r": 3.9, "burn_in": 1000},
        "oracle_method": "Monte Carlo oracle (M=5000 trajectory simulations)",
        "description": "Chaotic discrete-time system x_{t+1} = r*x_t*(1-x_t) in the fully chaotic regime.",
        "L_star_type": "monte_carlo",
    },
    "F4_MackeyGlass": {
        "family": "F4: Deterministic Chaos",
        "process": "Mackey-Glass Delay Differential Equation",
        "params": {"beta": 0.2, "gamma": 0.1, "tau": 17, "n": 10, "dt": 0.1},
        "oracle_method": "Monte Carlo oracle (M=5000)",
        "description": "Time-delay DDE with chaotic behavior at tau=17. Requires precise 17-step lookback.",
        "L_star_type": "monte_carlo",
    },
    "F5_GP_RBF": {
        "family": "F5: Gaussian Process",
        "process": "GP with RBF (Squared Exponential) kernel",
        "params": {"length_scale": 0.3, "variance": 1.0},
        "oracle_method": "Kriging closed-form posterior",
        "description": "Smooth, infinitely differentiable GP sample paths. Lengthscale controls correlation range.",
        "L_star_type": "analytic",
    },
    "F5_GP_Matern": {
        "family": "F5: Gaussian Process",
        "process": "GP with Matern-3/2 kernel",
        "params": {"length_scale": 0.3, "nu": 1.5, "variance": 1.0},
        "oracle_method": "Kriging closed-form posterior",
        "description": "GP with once-differentiable sample paths (nu=1.5). More realistic than RBF for physical processes.",
        "L_star_type": "analytic",
    },
    "F5_GP_Periodic": {
        "family": "F5: Gaussian Process",
        "process": "GP with Periodic kernel",
        "params": {"length_scale": 0.5, "period": 0.25, "variance": 1.0},
        "oracle_method": "Kriging closed-form posterior",
        "description": "GP with exact periodicity. Models cyclic patterns with stochastic amplitude variation.",
        "L_star_type": "analytic",
    },
    "F6_ChangePoint": {
        "family": "F6: Non-stationary",
        "process": "2-regime Change Point AR",
        "params": {
            "regime_1": {"phi": 0.3, "sigma": 1.0},
            "regime_2": {"phi": 0.9, "sigma": 1.0},
            "change_time": 0.5,
        },
        "oracle_method": "Piecewise oracle (regime-aware conditional mean)",
        "description": "Piecewise-stationary AR(1) with abrupt regime switch at t=0.5T.",
        "L_star_type": "piecewise_analytic",
    },
    "F6_RegimeSwitching": {
        "family": "F6: Non-stationary",
        "process": "Markov Regime-Switching AR",
        "params": {
            "regimes": [
                {"phi": 0.3, "sigma": 1.0},
                {"phi": 0.9, "sigma": 0.5},
            ],
            "transition_matrix": [[0.98, 0.02], [0.05, 0.95]],
        },
        "oracle_method": "HMM forward-backward (regime-conditional prediction)",
        "description": "Hidden Markov model switching between two AR regimes with different persistence.",
        "L_star_type": "monte_carlo",
    },
    "F7_Fourier": {
        "family": "F7: Parametric Trend + Seasonality",
        "process": "Fourier Harmonics (3 components)",
        "params": {"amplitudes": [1.0, 0.5, 0.25], "period": 48},
        "oracle_method": "Deterministic (L*=0, no irreducible noise)",
        "description": "Purely deterministic periodic signal. Tests whether models can exactly capture seasonality.",
        "L_star_type": "zero",
    },
    "F7_Polynomial": {
        "family": "F7: Parametric Trend + Seasonality",
        "process": "Polynomial Trend (degree 3)",
        "params": {"coeffs": [0.0, -0.5, 1.5, -0.8]},
        "oracle_method": "Deterministic (L*=0, no irreducible noise)",
        "description": "Cubic polynomial trend. Tests extrapolation capability with no stochastic component.",
        "L_star_type": "zero",
    },
    "F8_VAR": {
        "family": "F8: Multivariate Causal",
        "process": "VAR(1), 3-dimensional",
        "params": {
            "A": [[0.5, 0.3, 0.0], [0.0, 0.6, 0.2], [0.1, 0.0, 0.4]],
            "sigma": "0.5 * I_3",
        },
        "oracle_method": "Structural equation (conditional mean via Yule-Walker)",
        "description": "3-variable VAR(1) with sparse causal graph. Tests cross-variable information exploitation.",
        "L_star_type": "analytic",
    },
}


def generate_split(generator, n_samples: int, seed: int) -> np.ndarray:
    """Generate n_samples time series of length T_TOTAL."""
    rng = np.random.default_rng(seed)
    data, _ = generator.sample(n=n_samples, T=T_TOTAL, rng=rng)
    # data shape: (n, T, C)
    return data


def array_to_wide_dataframe(data: np.ndarray) -> pd.DataFrame:
    """Convert (n, T) or (n, T, C) array to wide-format DataFrame."""
    if data.ndim == 3 and data.shape[2] == 1:
        data = data[:, :, 0]  # univariate: squeeze channel dim

    if data.ndim == 2:
        # Univariate: columns = t_0, t_1, ..., t_{T-1}
        n, T = data.shape
        columns = [f"t_{t}" for t in range(T)]
        df = pd.DataFrame(data, columns=columns)
        df.insert(0, "sample_id", range(n))
    else:
        # Multivariate: columns = t_0_c0, t_0_c1, ..., t_{T-1}_c{C-1}
        n, T, C = data.shape
        columns = [f"t_{t}_c{c}" for t in range(T) for c in range(C)]
        df = pd.DataFrame(data.reshape(n, T * C), columns=columns)
        df.insert(0, "sample_id", range(n))
    return df


def main():
    generators = make_generators()

    print(f"Generating TSDiag benchmark dataset (8 families, {len(generators)} processes)")
    print(f"  Context length: {CONTEXT_LEN}")
    print(f"  Horizon: {HORIZON}")
    print(f"  Total length per sample: {T_TOTAL}")
    print(f"  Train samples: {N_TRAIN}")
    print(f"  Test samples: {N_TEST}")
    print(f"  Output: {OUTPUT_DIR}/")
    print(f"  Seeds: train={SEED_TRAIN}, test={SEED_TEST}")
    print()

    OUTPUT_DIR.mkdir(exist_ok=True)

    total_size = 0
    for gen_name, generator in generators.items():
        print(f"  [{gen_name}] Generating...", end=" ", flush=True)

        gen_dir = OUTPUT_DIR / gen_name
        gen_dir.mkdir(exist_ok=True)

        # Generate data
        train_data = generate_split(generator, N_TRAIN, SEED_TRAIN)
        test_data = generate_split(generator, N_TEST, SEED_TEST)

        # Save as wide-format parquet
        train_df = array_to_wide_dataframe(train_data)
        test_df = array_to_wide_dataframe(test_data)
        train_df.to_parquet(gen_dir / "train.parquet", index=False)
        test_df.to_parquet(gen_dir / "test.parquet", index=False)

        # Save as numpy
        if train_data.ndim == 3 and train_data.shape[2] == 1:
            np.save(gen_dir / "train.npy", train_data[:, :, 0])
            np.save(gen_dir / "test.npy", test_data[:, :, 0])
            shape_str = f"({train_data.shape[0]}, {train_data.shape[1]})"
            n_channels = 1
        else:
            np.save(gen_dir / "train.npy", train_data)
            np.save(gen_dir / "test.npy", test_data)
            shape_str = str(train_data.shape)
            n_channels = train_data.shape[2] if train_data.ndim == 3 else 1

        # Compute statistics
        flat_train = train_data.flatten()
        flat_test = test_data.flatten()
        stats = {
            "train": {
                "n_samples": int(train_data.shape[0]),
                "length": int(train_data.shape[1]),
                "n_channels": n_channels,
                "mean": float(np.mean(flat_train)),
                "std": float(np.std(flat_train)),
                "min": float(np.min(flat_train)),
                "max": float(np.max(flat_train)),
            },
            "test": {
                "n_samples": int(test_data.shape[0]),
                "length": int(test_data.shape[1]),
                "n_channels": n_channels,
                "mean": float(np.mean(flat_test)),
                "std": float(np.std(flat_test)),
                "min": float(np.min(flat_test)),
                "max": float(np.max(flat_test)),
            },
        }

        # Save metadata
        metadata = {
            "generator": gen_name,
            **GENERATOR_METADATA[gen_name],
            "data_config": {
                "context_length": CONTEXT_LEN,
                "horizon": HORIZON,
                "total_length": T_TOTAL,
                "n_channels": n_channels,
                "n_train": N_TRAIN,
                "n_test": N_TEST,
                "seed_train": SEED_TRAIN,
                "seed_test": SEED_TEST,
            },
            "statistics": stats,
        }
        with open(gen_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        # Track size
        dir_size = sum(
            os.path.getsize(gen_dir / f) for f in os.listdir(gen_dir)
        )
        total_size += dir_size
        print(f"done. shape={shape_str}, size={dir_size/1024/1024:.1f}MB")

    # Write top-level dataset card
    families = {}
    for gen_name in generators:
        family = GENERATOR_METADATA[gen_name]["family"]
        families.setdefault(family, []).append(gen_name)

    dataset_card = {
        "name": "TSDiag",
        "version": "1.0.0",
        "description": (
            "TSDiag: A Decomposable Synthetic Benchmark for Diagnosing "
            "Time-Series Forecasting Models. Contains 8 generator families "
            f"with {len(generators)} total processes, each with known "
            "Bayes-optimal predictors."
        ),
        "license": "MIT",
        "families": families,
        "generators": list(generators.keys()),
        "config": {
            "context_length": CONTEXT_LEN,
            "horizon": HORIZON,
            "total_length": T_TOTAL,
            "n_train": N_TRAIN,
            "n_test": N_TEST,
            "seed_train": SEED_TRAIN,
            "seed_test": SEED_TEST,
        },
        "format": {
            "parquet": (
                "Wide format. Univariate: columns [sample_id, t_0, ..., t_287]. "
                "Multivariate (C channels): columns [sample_id, t_0_c0, t_0_c1, ..., t_287_c{C-1}]. "
                "First 192 time steps are context, last 96 are forecast target."
            ),
            "npy": (
                "Numpy array. Univariate: shape (n_samples, 288). "
                "Multivariate: shape (n_samples, 288, C)."
            ),
        },
        "citation": (
            "TSDiag: A Decomposable Synthetic Benchmark for Diagnosing "
            "Time-Series Forecasting Models. NeurIPS 2026 Datasets & Benchmarks Track."
        ),
    }
    with open(OUTPUT_DIR / "dataset_info.json", "w") as f:
        json.dump(dataset_card, f, indent=2)

    print(f"\nDataset generation complete.")
    print(f"  Total generators: {len(generators)}")
    print(f"  Total size: {total_size/1024/1024:.0f} MB")
    print(f"  Output: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
