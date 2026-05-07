"""
TSDiag Full Experimental Pipeline v4 — ALL 17 MODELS
=====================================================
Complete experiment suite matching research_plan_v3.md Section 4.1:
  Linear/MLP:  LinearReg, DLinear, N-BEATS, N-HiTS
  Transformer: PatchTST, iTransformer, Autoformer
  SSM:         Mamba, S-Mamba
  Mixer:       TimeMixer, TSMixer, TimeKAN
  Filter:      PaiFilter, TexFilter
  Hybrid:      CATS, SegRNN, TimesNet
  Foundation:  Chronos-tiny

Experiments:
  E2: Diagnostic profiles (η matrix + EAV) — full N-grid × 8 seeds
  E5: Noise robustness (SNR sweep at N=2000)

Supports:
  --resume DIR       Resume from partial results (skip completed cells)
  --models NAMES     Run only specific models
  --generators NAMES Run only specific generators
  --quick            Reduced grid for testing
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from typing import Dict, Any, List

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Set env for Chronos before importing
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from tsdiag.generators.arma import AR
from tsdiag.generators.sde import OrnsteinUhlenbeck
from tsdiag.generators.long_memory import FractionalBrownianMotion, ARFIMA
from tsdiag.generators.chaos import LogisticMap, MackeyGlass
from tsdiag.generators.gp_kernel import KernelSynth
from tsdiag.generators.nonstationary import ChangePoint
from tsdiag.diagnose.error_decompose import decompose_errors
from tsdiag.transforms.noise import AddGaussian

from tsdiag.models.linear import LinearRegressionModel, DLinearModel
from tsdiag.models.patchtst import PatchTSTModel
from tsdiag.models.chronos import ChronosModel
from tsdiag.models.nbeats import NBEATSModel, NHiTSModel
from tsdiag.models.itransformer import iTransformerModel
from tsdiag.models.timesnet import TimesNetModel
from tsdiag.models.mamba_model import MambaModel
from tsdiag.models.timemixer import TimeMixerModel
from tsdiag.models.smamba import SMambaModel
from tsdiag.models.autoformer import AutoformerModel
from tsdiag.models.tsmixer import TSMixerModel
from tsdiag.models.segrnn import SegRNNModel
from tsdiag.models.paifilter import PaiFilterModel
from tsdiag.models.texfilter import TexFilterModel
from tsdiag.models.cats import CATSModel
from tsdiag.models.timekan import TimeKANModel

# ── Configuration ─────────────────────────────────────────────────────────────
HORIZON = 96
CONTEXT_LEN = 2 * HORIZON  # Must match decompose_errors internal: 2*horizon = 192
N_SEEDS = 8
N_GRID_FULL = [50, 100, 200, 500, 1000, 2000, 5000, 10000]
N_GRID_FAST = [50, 100, 200, 500, 1000, 2000, 5000]  # Drop N=10000 for heavy models
N_GRID_QUICK = [100, 500, 2000]
SNR_LEVELS = [-10, -5, 0, 5, 10, 20, 30]  # dB; inf handled separately
EPOCHS = 30
EPOCHS_QUICK = 10

GENERATOR_NAMES = [
    "AR1", "OU", "fBm_H08", "Logistic", "GP_RBF",
    "MackeyGlass", "ARFIMA", "ChangePoint",
]

# All 17 models from research_plan_v3
MODEL_NAMES = [
    # Linear/MLP
    "LinearReg", "DLinear", "NBEATS", "NHiTS",
    # Transformer
    "PatchTST", "iTransformer", "Autoformer",
    # SSM
    "Mamba", "S-Mamba",
    # Mixer
    "TimeMixer", "TSMixer", "TimeKAN",
    # Filter
    "PaiFilter", "TexFilter",
    # Hybrid
    "CATS", "SegRNN", "TimesNet",
    # Foundation
    "Chronos-tiny",
]


# ── Generator / model factories ───────────────────────────────────────────────
def make_generators():
    return {
        "AR1":         AR(phi=[0.7], sigma=1.0),
        "OU":          OrnsteinUhlenbeck(theta=1.0, mu=0.0, sigma=1.0, dt=0.01),
        "fBm_H08":     FractionalBrownianMotion(hurst=0.8),
        "Logistic":    LogisticMap(r=3.9),
        "GP_RBF":      KernelSynth(max_kernels=1),
        "MackeyGlass": MackeyGlass(beta=0.2, gamma=0.1, tau=17),
        "ARFIMA":      ARFIMA(d=0.3, sigma=1.0),
        "ChangePoint": ChangePoint(
            base_factory=lambda **kw: AR(**kw),
            change_times=[0.5],
            param_changes=[{"phi": [0.3], "sigma": 1.0}, {"phi": [0.9], "sigma": 1.0}],
        ),
    }


def make_model_factory(name: str, horizon: int, epochs: int, device: str):
    """Create a model factory lambda for any of the 17 models."""
    d = None if device == "auto" else device

    factories = {
        "LinearReg": lambda: LinearRegressionModel(horizon=horizon),
        "DLinear": lambda: DLinearModel(horizon=horizon, epochs=epochs, device=d),
        "NBEATS": lambda: NBEATSModel(horizon=horizon, epochs=epochs, device=d),
        "NHiTS": lambda: NHiTSModel(horizon=horizon, epochs=epochs, device=d),
        "PatchTST": lambda: PatchTSTModel(
            horizon=horizon, context_len=0,
            d_model=64, n_heads=4, n_layers=2,
            epochs=epochs, device=d),
        "iTransformer": lambda: iTransformerModel(
            horizon=horizon, d_model=64, n_heads=4, n_layers=2,
            epochs=epochs, device=d),
        "Autoformer": lambda: AutoformerModel(
            horizon=horizon, d_model=512, d_ff=2048, e_layers=2, n_heads=8,
            epochs=epochs, device=d),
        "Mamba": lambda: MambaModel(
            horizon=horizon, d_model=64, n_layers=2,
            epochs=epochs, device=d),
        "S-Mamba": lambda: SMambaModel(
            horizon=horizon, d_model=64,
            epochs=epochs, device=d),
        "TimeMixer": lambda: TimeMixerModel(
            horizon=horizon, d_model=16, d_ff=32, down_sampling_layers=2,
            epochs=epochs, device=d),
        "TSMixer": lambda: TSMixerModel(
            horizon=horizon, d_model=512, e_layers=2,
            epochs=epochs, device=d),
        "TimeKAN": lambda: TimeKANModel(
            horizon=horizon,
            epochs=epochs, device=d),
        "PaiFilter": lambda: PaiFilterModel(
            horizon=horizon,
            epochs=epochs, device=d),
        "TexFilter": lambda: TexFilterModel(
            horizon=horizon,
            epochs=epochs, device=d),
        "CATS": lambda: CATSModel(
            horizon=horizon,
            epochs=epochs, device=d),
        "SegRNN": lambda: SegRNNModel(
            horizon=horizon,
            epochs=epochs, device=d),
        "TimesNet": lambda: TimesNetModel(
            horizon=horizon, d_model=16, d_ff=32, top_k=5,
            epochs=epochs, device=d),
        "Chronos-tiny": lambda: ChronosModel(
            horizon=horizon, model_size="tiny",
            device_map=device, num_samples=20, batch_size=64),
    }

    if name not in factories:
        raise ValueError(f"Unknown model: {name}. Available: {list(factories.keys())}")
    return factories[name]


# ── Shared eval helper ─────────────────────────────────────────────────────────
def run_decompose(model_factory, generator, horizon: int, n_grid: List[int],
                  n_seeds: int, snr_db: float = float("inf")) -> Dict:
    """Run error decomposition for one (model, generator, SNR) cell.

    NOTE: context_len = 2*horizon (matches decompose_errors internal logic).
    """
    if np.isfinite(snr_db):
        noise = AddGaussian(snr_db=snr_db)
    else:
        noise = None

    ctx_len = 2 * horizon  # MUST match decompose_errors internal
    T_total = ctx_len + horizon
    n_test = 500

    rng_test = np.random.default_rng(9999)
    x_test_full, _ = generator.sample(n=n_test, T=T_total, rng=rng_test)
    if noise is not None:
        rng_n = np.random.default_rng(888)
        x_test_full = noise(x_test_full, rng_n)
    X_test = x_test_full[:, :ctx_len, :]
    y_test = x_test_full[:, ctx_len:, :]

    def _train_fn(X_tr, y_tr, seed, _mf=model_factory, _noise=noise):
        if _noise is not None:
            rng_n2 = np.random.default_rng(seed + 77)
            X_tr = _noise(X_tr, rng_n2)
        m = _mf()
        m.fit(X_tr, y_tr, seed=seed)
        return m

    def _eval_fn(model, _, _Xt=X_test, _yt=y_test):
        y_hat = model.predict(_Xt)
        return float(np.mean((y_hat - _yt) ** 2))

    decomps = decompose_errors(
        train_fn=_train_fn,
        eval_fn=_eval_fn,
        generator=generator,
        horizon=horizon,
        n_grid=n_grid,
        n_seeds=n_seeds,
        rng=np.random.default_rng(42),
    )

    return {
        str(N): {
            "total": d.total,
            "irreducible": d.irreducible,
            "approximation": d.approximation,
            "estimation": d.estimation,
            "optimization": d.optimization,
            "eta": (d.total - d.irreducible) / max(d.irreducible, 1e-8),
        }
        for N, d in decomps.items()
    }


# ── E2: Diagnostic profiles ─────────────────────────────────────────────────
def run_e2_profiles(generators: dict, model_names: List[str],
                    n_grid: List[int], n_seeds: int,
                    epochs: int, device: str, existing: dict = None) -> Dict:
    """Run E2 with resume support. Skips cells already in 'existing'."""
    print("\n" + "=" * 70)
    print("=== E2: Diagnostic Profiles (SNR=∞, full N-grid) ===")
    print("=" * 70)
    results = existing if existing else {}

    total_cells = len(generators) * len(model_names)
    done = sum(1 for g in results.values() for m in g.values()
               if isinstance(m, dict) and "error" not in m and m)
    print(f"  Total cells: {total_cells}, Already done: {done}")

    for gen_name, generator in generators.items():
        if gen_name not in results:
            results[gen_name] = {}
        for model_name in model_names:
            # Skip if already completed
            if model_name in results[gen_name]:
                existing_entry = results[gen_name][model_name]
                if isinstance(existing_entry, dict) and "error" not in existing_entry and existing_entry:
                    print(f"  [SKIP] {gen_name} × {model_name} (already done)")
                    continue

            t0 = time.time()
            print(f"  {gen_name} × {model_name} ...", end=" ", flush=True)
            try:
                mf = make_model_factory(model_name, HORIZON, epochs, device)
                r = run_decompose(mf, generator, HORIZON, n_grid, n_seeds)
                results[gen_name][model_name] = r
                N_max = max(int(k) for k in r)
                eta = r[str(N_max)]["eta"]
                elapsed = time.time() - t0
                print(f"η@N={N_max}={eta:.3f} ({elapsed:.1f}s)")
            except Exception as e:
                results[gen_name][model_name] = {"error": str(e)}
                print(f"ERROR: {e} ({time.time()-t0:.1f}s)")

            # Save after each cell (for resume)
            yield results

    return results


# ── E5: Noise robustness ───────────────────────────────────────────────────────
def run_e5_noise(generators: dict, model_names: List[str],
                 snr_levels: List[float], n_seeds: int,
                 epochs: int, device: str, existing: dict = None) -> Dict:
    """Run E5 with resume support."""
    print("\n" + "=" * 70)
    print("=== E5: Noise Robustness (SNR sweep at N=2000) ===")
    print("=" * 70)
    results = existing if existing else {}
    n_fixed = 2000

    for gen_name, generator in generators.items():
        if gen_name not in results:
            results[gen_name] = {}
        for model_name in model_names:
            if model_name not in results[gen_name]:
                results[gen_name][model_name] = {}

            mf = make_model_factory(model_name, HORIZON, epochs, device)

            for snr in snr_levels + [float("inf")]:
                snr_key = str(snr) if np.isfinite(snr) else "inf"

                # Skip if done
                if snr_key in results[gen_name][model_name]:
                    entry = results[gen_name][model_name][snr_key]
                    if isinstance(entry, dict) and "error" not in entry:
                        continue

                t0 = time.time()
                try:
                    r = run_decompose(mf, generator, HORIZON, [n_fixed], n_seeds,
                                     snr_db=snr)
                    eta = r[str(n_fixed)]["eta"]
                    results[gen_name][model_name][snr_key] = r[str(n_fixed)]
                    print(f"  {gen_name} × {model_name} SNR={snr_key:>4}: "
                          f"η={eta:.3f} ({time.time()-t0:.1f}s)")
                except Exception as e:
                    results[gen_name][model_name][snr_key] = {"error": str(e)}
                    print(f"  {gen_name} × {model_name} SNR={snr_key}: ERROR {e}")

            # Save after each model
            yield results

    return results


# ── JSON helpers ─────────────────────────────────────────────────────────────
def _jsonify(obj):
    if isinstance(obj, dict):
        return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return str(obj)
    return obj


def save_results(all_results: dict, out_dir: str):
    with open(f"{out_dir}/results.json", "w") as f:
        json.dump(_jsonify(all_results), f, indent=2)


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="TSDiag Full Experiments v4 — 17 Models")
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: N=[100,500,2000], 3 seeds, 10 epochs")
    parser.add_argument("--fast", action="store_true",
                        help="Fast mode: N=[50..5000] (no 10000), 4 seeds, 30 epochs")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--models", default="all",
                        help="Comma-separated model names, or 'all'")
    parser.add_argument("--generators", default="all",
                        help="Comma-separated generator names, or 'all'")
    parser.add_argument("--experiments", default="e2,e5",
                        help="Comma-separated: e2,e5")
    parser.add_argument("--resume", default=None,
                        help="Resume from existing results directory")
    args = parser.parse_args()

    quick = args.quick
    fast = args.fast
    if quick:
        n_grid = N_GRID_QUICK
        epochs = EPOCHS_QUICK
        snr_levels = [-5, 0, 10, 30]
        n_seeds = 3
    elif fast:
        n_grid = N_GRID_FAST
        epochs = EPOCHS
        snr_levels = SNR_LEVELS
        n_seeds = 4
    else:
        n_grid = N_GRID_FULL
        epochs = EPOCHS
        snr_levels = SNR_LEVELS
        n_seeds = N_SEEDS

    if args.models == "all":
        model_names = list(MODEL_NAMES)
    else:
        model_names = [m.strip() for m in args.models.split(",")]

    if args.generators == "all":
        gen_names_to_run = list(GENERATOR_NAMES)
    else:
        gen_names_to_run = [g.strip() for g in args.generators.split(",")]

    exps = set(args.experiments.split(","))

    all_generators = make_generators()
    generators = {k: v for k, v in all_generators.items() if k in gen_names_to_run}

    # Setup output directory
    if args.resume:
        out_dir = args.resume
        print(f"Resuming from: {out_dir}")
        with open(f"{out_dir}/results.json") as f:
            all_results = json.load(f)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = f"experiments/results/full_v4_{ts}"
        os.makedirs(out_dir, exist_ok=True)
        all_results = {}

    # Update config
    all_results["config"] = {
        "horizon": HORIZON, "context_len": CONTEXT_LEN,
        "n_grid": n_grid, "n_seeds": n_seeds, "snr_levels": snr_levels,
        "model_names": model_names, "generator_names": list(generators.keys()),
        "quick": quick, "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "version": "v4", "epochs": epochs,
    }

    print(f"\nTSDiag Full Experiments v4 — 17 Models")
    print(f"  Models ({len(model_names)}): {model_names}")
    print(f"  Generators ({len(generators)}): {list(generators.keys())}")
    print(f"  N-grid:     {n_grid}")
    print(f"  Seeds:      {n_seeds}")
    print(f"  SNR levels: {snr_levels + [float('inf')]}")
    print(f"  Epochs:     {epochs}")
    print(f"  Out dir:    {out_dir}")
    print(f"  Experiments: {exps}")
    print()

    t_start = time.time()

    # ── E2: Diagnostic profiles ──
    if "e2" in exps:
        existing_e2 = all_results.get("e2_profiles", {})
        for results in run_e2_profiles(generators, model_names, n_grid, n_seeds,
                                       epochs, args.device, existing_e2):
            all_results["e2_profiles"] = results
            save_results(all_results, out_dir)

    # ── E5: Noise robustness ──
    if "e5" in exps:
        existing_e5 = all_results.get("e5_noise", {})
        for results in run_e5_noise(generators, model_names, snr_levels, n_seeds,
                                    epochs, args.device, existing_e5):
            all_results["e5_noise"] = results
            save_results(all_results, out_dir)

    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"Total time: {elapsed/3600:.1f} hours ({elapsed/60:.0f} min)")
    print(f"Results saved to {out_dir}/results.json")

    # Print summary
    if "e2_profiles" in all_results:
        e2 = all_results["e2_profiles"]
        done = sum(1 for g in e2.values() for m in g.values()
                   if isinstance(m, dict) and "error" not in m and m)
        errs = sum(1 for g in e2.values() for m in g.values()
                   if isinstance(m, dict) and "error" in m)
        print(f"  E2: {done} completed, {errs} errors, "
              f"{len(generators)*len(model_names)-done-errs} remaining")


if __name__ == "__main__":
    main()
