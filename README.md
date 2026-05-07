# TSDiag: A Decomposable Synthetic Benchmark for Diagnosing Time-Series Forecasting Models

<p align="center">
  <a href="#installation">Installation</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#framework-overview">Framework</a> •
  <a href="#generators">Generators</a> •
  <a href="#models">Models</a> •
  <a href="#experiments">Experiments</a> •
  <a href="#citation">Citation</a>
</p>

---

**TSDiag** upgrades time-series forecasting evaluation from *passive ranking* to *causal diagnosis*. It pairs controlled synthetic generators with Bayes-optimal oracles and a multi-scale training protocol to decompose forecasting error into four actionable components:

```
L_total = L* (irreducible) + L_approx (architecture) + L_est (data) + L_opt (optimization)
```

Each term maps to a concrete prescription: change the architecture, collect more data, or tune the optimizer.

## Key Features

- **8 generator families** spanning linear, long-memory, chaotic, SDE, GP, non-stationary, trend/seasonality, and multivariate dynamics
- **Bayes-optimal oracles** for every generator (analytic or Monte Carlo)
- **4-term error decomposition** via N-grid protocol with power-law fitting
- **Error Attribution Vector (EAV)** for prescriptive model diagnosis
- **Data-efficiency profiling** with scaling exponent estimation and spurious convergence detection
- **Normalized metric η** for difficulty-adjusted cross-task comparison
- **catch22 fingerprint model selection** for real-world transfer without retraining
- **16 model adapters** across 6 architectural families with unified train/predict interface

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-org>/tsdiag.git
cd tsdiag

# Install in editable mode with development dependencies
pip install -e ".[dev]"

# Install model dependencies (PyTorch + transformers for deep learning models)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install transformers einops
```

### Requirements

- Python >= 3.10
- NumPy >= 1.24
- SciPy >= 1.10
- statsmodels >= 0.14
- pycatch22
- PyTorch >= 2.0 (for deep learning models)

## Quick Start

### 1. Generate Synthetic Data

```python
import numpy as np
from tsdiag.generators.arma import AR
from tsdiag.generators.gp_kernel import KernelSynth
from tsdiag.transforms.noise import AddGaussian

rng = np.random.default_rng(42)

# Single generator
gen = AR(phi=[0.7], sigma=1.0)
data, meta = gen.sample(n=100, T=288, rng=rng)
print(data.shape)  # (100, 288, 1)

# Composable pipeline: GP + Gaussian noise at 10 dB SNR
pipeline = KernelSynth(max_kernels=3) >> AddGaussian(snr_db=10)
data, meta = pipeline.sample(n=100, T=512, rng=rng)
```

### 2. Compute Error Decomposition

```python
from tsdiag.diagnose.error_decompose import decompose_errors
from tsdiag.models.patchtst import PatchTSTModel

# Run decomposition for a single (model, generator) pair
result = decompose_errors(
    model_class=PatchTSTModel,
    generator=AR(phi=[0.7], sigma=1.0),
    n_grid=[50, 100, 200, 500, 1000, 2000, 5000, 10000],
    n_seeds=8,
    horizon=24,
    context_len=96,
)

print(f"L*     (irreducible):  {result.L_star:.4f}")
print(f"L_approx (architecture): {result.L_approx:.4f}")
print(f"L_est  (data gap):     {result.L_est:.4f}")
print(f"L_opt  (optimization): {result.L_opt:.4f}")
print(f"η (normalized gap):    {result.eta:.4f}")
print(f"EAV: {result.eav}")  # [approx_frac, est_frac, opt_frac]
```

### 3. Fingerprint-Based Model Selection

```python
from tsdiag.diagnose.features import catch22_features

# Extract catch22 features from a time series
features = catch22_features(data[:, :, 0])  # shape: (100, 22)

# Match to nearest training generator for model recommendation
# (see experiments/run_supplement_s3.py for the full pipeline)
```

## Framework Overview

TSDiag operates in three stages:

### Stage 1: Synthetic Data Generation
Controlled generators with known Bayes-optimal predictors produce training data at multiple scales.

### Stage 2: Error Decomposition & Diagnosis
The N-grid protocol trains each model at 8 dataset sizes {50, 100, 200, 500, 1K, 2K, 5K, 10K} with 8 seeds, then fits a power law `L(N) = a·N^{-α} + L_∞` to extract:
- **L\*** — irreducible noise floor (from oracle)
- **L_approx** = L_∞ - L\* — architecture bottleneck
- **L_est** = L(N) - L_∞ — data insufficiency (decays with more data)
- **L_opt** = std across seeds — optimization variance

### Stage 3: Fingerprint-Based Transfer
catch22 features bridge synthetic diagnostics to real-world datasets via nearest-neighbor model recommendation.

## Generators

| Family | Generators | Oracle Type |
|--------|-----------|-------------|
| F1: Linear Autoregressive | AR(1), ARFIMA | Analytic (Yule-Walker) |
| F2: Stochastic DE | Ornstein-Uhlenbeck, GBM | Analytic (transition density) |
| F3: Long Memory | Fractional Brownian Motion | Monte Carlo |
| F4: Chaos | Logistic Map, Mackey-Glass | Monte Carlo |
| F5: Gaussian Process | GP-RBF, GP-Matern, GP-Periodic | Analytic (Kriging) |
| F6: Non-stationary | Change Point, Regime Switching | Piecewise / Monte Carlo |
| F7: Trend + Seasonality | Fourier, Polynomial | Deterministic (L\*=0) |
| F8: Multivariate | VAR(1) | Analytic (Yule-Walker) |

### Composition Operators

```python
from tsdiag.generators.trend import Linear
from tsdiag.generators.seasonality import Fourier
from tsdiag.transforms.noise import AddGaussian

# Additive composition
signal = Linear(slope=0.01) + Fourier(amplitudes=[1.0], period=24)

# Pipeline with noise injection
noisy_signal = signal >> AddGaussian(snr_db=6)

# Generate
data, meta = noisy_signal.sample(n=500, T=288, rng=np.random.default_rng(0))
```

## Models

16 model adapters with a unified `ForecastModel` interface:

| Family | Models |
|--------|--------|
| Linear / MLP | LinearRegression, DLinear, N-BEATS, N-HiTS |
| Transformer | PatchTST, iTransformer, Autoformer |
| State-Space (SSM) | Mamba, S-Mamba |
| Mixer | TimeMixer, TSMixer, TimeKAN |
| Frequency Filter | PaiFilter, TexFilter |
| Hybrid | CATS, SegRNN, TimesNet |

Each adapter exposes:

```python
class ForecastModel:
    def fit(self, X_train, y_train, **kwargs) -> None: ...
    def predict(self, X_context) -> np.ndarray: ...
```

## Experiments

### Reproduce All Results

```bash
# Full experiment suite (requires 8× A100 GPUs, ~4 hours)
cd experiments
python run_full_v4.py --output results/full_v4/

# Quick test run (reduced grid, ~10 minutes on 1 GPU)
python run_full_v4.py --quick --output results/quick_test/

# Parallel execution across multiple GPUs
python run_full_v4_parallel.py --n_gpus 8 --output results/full_v4/

# Noise robustness experiment (E5)
python run_full_v4.py --experiment e5 --output results/e5/

# Model selection experiment (S3)
python run_supplement_s3.py

# Generate paper figures
cd ../PaperWrite
python generate_figs_v4.py
```

### Generate Benchmark Dataset

```bash
# Generate the full benchmark dataset (8 families, 15 generators)
python generate_dataset.py
# Output: dataset/ directory with Parquet + NumPy files

# Upload to HuggingFace (requires token)
python upload_dataset.py
```

## Project Structure

```
tsdiag/
├── tsdiag/                  # Core library (pip-installable)
│   ├── core.py              # Base abstractions: Generator, Transform, Sum, Product, Pipe
│   ├── generators/          # 8 families of synthetic data generators
│   │   ├── arma.py          # AR, MA, ARMA, SARIMA, RandomWalk, GARCH
│   │   ├── sde.py           # OrnsteinUhlenbeck, GBM, CIR, JumpDiffusion
│   │   ├── chaos.py         # LogisticMap, Lorenz, Rossler, MackeyGlass, VanDerPol
│   │   ├── long_memory.py   # FractionalBrownianMotion, ARFIMA
│   │   ├── gp_kernel.py     # GPGenerator, KernelSynth, kernel bank
│   │   ├── nonstationary.py # ChangePoint, RegimeSwitching
│   │   ├── multivariate.py  # VAR
│   │   ├── trend.py         # Linear, Polynomial, Exponential, ...
│   │   ├── seasonality.py   # Fourier, MultiScale, Triangle, ...
│   │   └── composite.py     # Real-world composite scenarios
│   ├── models/              # 16 unified model adapters
│   │   ├── base.py          # ForecastModel abstract base class
│   │   ├── linear.py        # DLinear, LinearRegression
│   │   ├── patchtst.py      # PatchTST
│   │   ├── itransformer.py  # iTransformer
│   │   ├── nbeats.py        # N-BEATS, N-HiTS
│   │   ├── mamba_model.py   # Mamba
│   │   └── ...              # TimeMixer, TSMixer, Autoformer, CATS, SegRNN, etc.
│   ├── transforms/          # Noise injection and data corruption
│   │   ├── noise.py         # AddGaussian, ColoredNoise, HeavyTail, ...
│   │   └── corruption.py    # Missing values, outliers
│   └── diagnose/            # Diagnostic infrastructure
│       ├── oracle.py        # Bayes-optimal predictors (analytic + MC)
│       ├── error_decompose.py  # 4-term decomposition + power-law fitting
│       ├── features.py      # catch22 feature extraction
│       └── coverage.py      # Synthetic-vs-real distribution matching
├── experiments/             # Experiment scripts
│   ├── run_full_v4.py       # Main experiment pipeline (E2 + E5)
│   ├── run_full_v4_parallel.py  # Multi-GPU parallel version
│   ├── run_e8_v3.py         # Real-world validation (E8)
│   ├── run_supplement_s1.py # Colored/heavy-tail noise
│   ├── run_supplement_s3.py # Fingerprint model selection
│   └── data/real_world/     # ETTh1, ETTh2, Weather (public datasets)
├── tests/                   # pytest unit tests
│   ├── test_core.py
│   ├── test_generators/
│   ├── test_transforms/
│   └── test_diagnose/
├── generate_dataset.py      # Generate shareable benchmark dataset
├── pyproject.toml           # Package configuration
└── README.md                # This file
```

## Running Tests

```bash
# Run full test suite
pytest

# Run with coverage
pytest --cov=tsdiag --cov-report=html

# Run specific test module
pytest tests/test_generators/test_arma.py -v
```

## Diagnostic Output Example

For a given (model, generator) pair, TSDiag produces:

```
Model: PatchTST | Generator: AR(1)
─────────────────────────────────────
  L*       = 0.982  (irreducible noise floor)
  L_approx = 0.015  (architecture bottleneck)
  L_est    = 0.043  (data insufficiency at N=2000)
  L_opt    = 0.008  (optimization variance)
  η        = 0.067  (normalized gap from oracle)
  α        = 0.72   (scaling exponent)

  EAV = [0.23, 0.65, 0.12]  →  Prescription: COLLECT MORE DATA
```

## Citation

If you use TSDiag in your research, please cite:

```bibtex
@inproceedings{tsdiag2026,
  title={TSDiag: A Decomposable Synthetic Benchmark for Diagnosing Time-Series Forecasting Models},
  author={Anonymous},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS), Datasets \& Benchmarks Track},
  year={2026}
}
```

## License

This project is released under the [MIT License](LICENSE).

## Acknowledgments

- Model architectures are adapted from [Time-Series-Library](https://github.com/thuml/Time-Series-Library)
- Generator design builds upon [SynTSBench](https://github.com/SynTSBench/SynTSBench)
- Feature extraction uses [pycatch22](https://github.com/DynamicsAndNeuralSystems/pycatch22)
