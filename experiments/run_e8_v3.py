"""
E8 v3: N-aware Real-World Validation.

Key insight: Instead of recommending the asymptotic best (N_max),
match the target dataset's effective training size to the closest N-grid point,
then recommend the best model AT THAT N.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tsdiag.diagnose.features import catch22_features
from tsdiag.models.linear import LinearRegressionModel, DLinearModel
from tsdiag.models.patchtst import PatchTSTModel
from tsdiag.models.nbeats import NBEATSModel, NHiTSModel
from tsdiag.models.itransformer import iTransformerModel
from tsdiag.models.mamba_model import MambaModel

HORIZON = 24
CONTEXT_LEN = 120
N_SEEDS = 3
N_GRID = [50, 100, 200, 500, 1000, 2000, 5000, 10000]

MODEL_FACTORIES = {
    "LinearReg":    lambda: LinearRegressionModel(horizon=HORIZON),
    "DLinear":      lambda: DLinearModel(horizon=HORIZON, epochs=30),
    "PatchTST":     lambda: PatchTSTModel(horizon=HORIZON, context_len=0,
                                          d_model=64, n_heads=4, n_layers=2, epochs=30),
    "NBEATS":       lambda: NBEATSModel(horizon=HORIZON, epochs=30),
    "NHiTS":        lambda: NHiTSModel(horizon=HORIZON, epochs=30),
    "iTransformer": lambda: iTransformerModel(horizon=HORIZON, epochs=30),
    "Mamba":        lambda: MambaModel(horizon=HORIZON, epochs=30),
}

DATA_DIR = Path("experiments/data/real_world")
DATASETS = {
    "ETTh1": {"file": "ETTh1.csv", "target": "OT"},
    "ETTh2": {"file": "ETTh2.csv", "target": "OT"},
    "ETTm1": {"file": "ETTm1.csv", "target": "OT"},
    "ETTm2": {"file": "ETTm2.csv", "target": "OT"},
    "Weather": {"file": "weather.csv", "target": "OT"},
}


def find_closest_N(n_train: int) -> str:
    """Find the closest N-grid point to the actual training size."""
    dists = [abs(n - n_train) for n in N_GRID]
    return str(N_GRID[np.argmin(dists)])


def get_best_at_N(e2_gen: dict, n_key: str, models: list) -> tuple:
    """Get the best model at a specific N point, and Top-3."""
    etas = {}
    for m in models:
        entry = e2_gen.get(m, {}).get(n_key, {})
        eta = entry.get("eta", float("nan"))
        if isinstance(eta, str):
            eta = float("nan")
        etas[m] = eta if not np.isnan(eta) else float("inf")
    ranked = sorted(models, key=lambda m: etas[m])
    return ranked[0], ranked[:3], etas


def load_dataset(name: str, config: dict) -> np.ndarray:
    filepath = DATA_DIR / config["file"]
    if not filepath.exists():
        return None
    df = pd.read_csv(filepath)
    series = df[config["target"]].values.astype(np.float64)
    series = series[~np.isnan(series)]
    mu, sigma = series.mean(), series.std() + 1e-8
    series = (series - mu) / sigma
    T_window = CONTEXT_LEN + HORIZON
    n_windows = len(series) - T_window + 1
    max_windows = min(n_windows, 2000)
    step = max(1, n_windows // max_windows)
    indices = np.arange(0, n_windows, step)[:max_windows]
    windows = np.array([series[i:i+T_window] for i in indices])
    return windows.reshape(-1, T_window, 1)


def extract_features(windows: np.ndarray) -> np.ndarray:
    n = min(200, windows.shape[0])
    feats = []
    for i in range(n):
        f = catch22_features(windows[i, :CONTEXT_LEN, 0])
        feats.append(f)
    arr = np.array(feats, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    return arr.mean(axis=0)


def train_evaluate(model_factory, windows: np.ndarray, seed: int = 0) -> float:
    n = windows.shape[0]
    n_train = int(n * 0.8)
    X_train = windows[:n_train, :CONTEXT_LEN, :]
    y_train = windows[:n_train, CONTEXT_LEN:, :]
    X_test = windows[n_train:, :CONTEXT_LEN, :]
    y_test = windows[n_train:, CONTEXT_LEN:, :]
    model = model_factory()
    try:
        model.fit(X_train, y_train, seed=seed)
        preds = model.predict(X_test)
        return float(np.mean((preds - y_test) ** 2))
    except Exception as e:
        return float("nan")


def main():
    t_start = time.time()
    out_dir = Path("experiments/results/e8_realworld_v3")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Generator features ──
    print("=== Step 1: Generator fingerprints ===")
    from tsdiag.generators.arma import AR
    from tsdiag.generators.sde import OrnsteinUhlenbeck
    from tsdiag.generators.long_memory import FractionalBrownianMotion, ARFIMA
    from tsdiag.generators.chaos import LogisticMap, MackeyGlass
    from tsdiag.generators.gp_kernel import KernelSynth
    from tsdiag.generators.nonstationary import ChangePoint

    TRAIN_GENERATORS = {
        "AR1": AR(phi=[0.7], sigma=1.0),
        "OU": OrnsteinUhlenbeck(theta=1.0, mu=0.0, sigma=1.0, dt=0.01),
        "fBm_H08": FractionalBrownianMotion(hurst=0.8),
        "Logistic": LogisticMap(r=3.9),
        "GP_RBF": KernelSynth(max_kernels=1),
        "MackeyGlass": MackeyGlass(beta=0.2, gamma=0.1, tau=17),
        "ARFIMA": ARFIMA(d=0.3, sigma=1.0),
        "ChangePoint": ChangePoint(
            base_factory=lambda **kw: AR(**kw),
            change_times=[0.5],
            param_changes=[{"phi": [0.3], "sigma": 1.0}, {"phi": [0.9], "sigma": 1.0}],
        ),
    }

    train_features = {}
    for name, gen in TRAIN_GENERATORS.items():
        x, _ = gen.sample(n=200, T=CONTEXT_LEN, rng=np.random.default_rng(1))
        feats = [catch22_features(x[i, :, 0]) for i in range(200)]
        arr = np.array(feats, dtype=np.float64)
        arr = np.where(np.isfinite(arr), arr, 0.0)
        train_features[name] = arr.mean(axis=0)
    print(f"  {len(train_features)} generators")

    # ── Load E2 data ──
    print("\n=== Step 2: Load E2 profiles ===")
    with open("experiments/results/full_v2_20260506_135108/results.json") as f:
        e2_data = json.load(f)
    e2 = e2_data["e2_profiles"]
    models = list(MODEL_FACTORIES.keys())

    # Normalize features
    train_names = list(train_features.keys())
    train_arr = np.array([train_features[n] for n in train_names])
    mu = train_arr.mean(axis=0)
    sd = train_arr.std(axis=0) + 1e-8
    train_arr_n = (train_arr - mu) / sd

    # ── Evaluate ──
    print("\n=== Step 3: Evaluate datasets (N-aware) ===")
    results = {}

    # Re-use v2 real results to avoid re-training
    v2_path = Path("experiments/results/e8_realworld_v2/results.json")
    if v2_path.exists():
        with open(v2_path) as f:
            v2_data = json.load(f)
        cached_mse = {k: v["mse_results"] for k, v in v2_data.get("datasets", {}).items()}
    else:
        cached_mse = {}

    for ds_name, ds_config in DATASETS.items():
        print(f"\n  [{ds_name}]")
        windows = load_dataset(ds_name, ds_config)
        if windows is None:
            continue

        n_total = windows.shape[0]
        n_train = int(n_total * 0.8)
        print(f"    Windows: {windows.shape}, n_train={n_train}")

        # Fingerprint
        phi_real = extract_features(windows)
        phi_real_n = (phi_real - mu) / sd
        dists = np.linalg.norm(train_arr_n - phi_real_n, axis=1)
        nn_idx = int(np.argmin(dists))
        nn_gen = train_names[nn_idx]

        # N-aware: find closest N in grid to actual training size
        closest_N = find_closest_N(n_train)
        print(f"    NN generator: {nn_gen}, closest N-grid: {closest_N}")

        # Get recommendations at THREE N points for comparison
        gen_e2 = e2.get(nn_gen, {})

        # Strategy 1: N-max recommendation (original)
        nmax_key = str(max(N_GRID))
        nmax_best, nmax_top3, _ = get_best_at_N(gen_e2, nmax_key, models)

        # Strategy 2: N-aware recommendation (new)
        naware_best, naware_top3, _ = get_best_at_N(gen_e2, closest_N, models)

        # Strategy 3: Conservative (use small-N recommendation)
        small_N = "500"
        small_best, small_top3, _ = get_best_at_N(gen_e2, small_N, models)

        print(f"    N-max ({nmax_key}) pred: {nmax_best}, Top-3: {nmax_top3}")
        print(f"    N-aware ({closest_N}) pred: {naware_best}, Top-3: {naware_top3}")
        print(f"    Conservative (500) pred: {small_best}, Top-3: {small_top3}")

        # Get real MSE results (from cache or compute)
        if ds_name in cached_mse:
            mse_results = cached_mse[ds_name]
            print(f"    [Using cached MSE results]")
        else:
            print(f"    Training {len(MODEL_FACTORIES)} models...")
            mse_results = {}
            for mname, mf in MODEL_FACTORIES.items():
                mses = [train_evaluate(mf, windows, seed=s) for s in range(N_SEEDS)]
                mse_results[mname] = float(np.nanmean(mses))

        valid = {k: v for k, v in mse_results.items() if not np.isnan(v)}
        ranked = sorted(valid, key=valid.get)
        oracle_best = ranked[0]
        oracle_top3 = ranked[:3]

        # Metrics for each strategy
        def compute_metrics(pred_best, pred_top3, label):
            hit1 = pred_best == oracle_best
            hit3 = pred_best in oracle_top3
            top3_hit = any(m in oracle_top3 for m in pred_top3)
            overlap = len(set(pred_top3) & set(oracle_top3)) / 3
            pred_rank = ranked.index(pred_best) + 1 if pred_best in ranked else len(ranked)
            return {
                "hit1": hit1, "hit3": hit3,
                "top3_hit": top3_hit, "top3_overlap": overlap,
                "rank": pred_rank,
            }

        m_nmax = compute_metrics(nmax_best, nmax_top3, "nmax")
        m_naware = compute_metrics(naware_best, naware_top3, "naware")
        m_small = compute_metrics(small_best, small_top3, "conservative")

        print(f"    Oracle: {oracle_best}, Top-3: {oracle_top3}")
        print(f"    N-max:   Hit@1={m_nmax['hit1']}, Top3-hit={m_nmax['top3_hit']}, rank={m_nmax['rank']}")
        print(f"    N-aware: Hit@1={m_naware['hit1']}, Top3-hit={m_naware['top3_hit']}, rank={m_naware['rank']}")
        print(f"    Conserv: Hit@1={m_small['hit1']}, Top3-hit={m_small['top3_hit']}, rank={m_small['rank']}")

        results[ds_name] = {
            "nn_generator": nn_gen,
            "n_train": n_train,
            "closest_N": closest_N,
            "oracle_best": oracle_best,
            "oracle_top3": oracle_top3,
            "oracle_ranking": ranked,
            "mse_results": mse_results,
            "strategy_nmax": {"predicted": nmax_best, "top3": nmax_top3, **m_nmax},
            "strategy_naware": {"predicted": naware_best, "top3": naware_top3, **m_naware},
            "strategy_conservative": {"predicted": small_best, "top3": small_top3, **m_small},
        }

    # ── Aggregate ──
    print("\n\n" + "=" * 60)
    print("=== E8 v3 AGGREGATE (N-aware) ===")
    print("=" * 60)

    for strategy in ["nmax", "naware", "conservative"]:
        key = f"strategy_{strategy}"
        hit1s = [v[key]["hit1"] for v in results.values()]
        hit3s = [v[key]["hit3"] for v in results.values()]
        top3_hits = [v[key]["top3_hit"] for v in results.values()]
        overlaps = [v[key]["top3_overlap"] for v in results.values()]
        ranks = [v[key]["rank"] for v in results.values()]

        print(f"\n  [{strategy.upper()}]")
        print(f"    Top-1 Acc:       {np.mean(hit1s):.3f}")
        print(f"    Top-3 Acc:       {np.mean(hit3s):.3f}")
        print(f"    Top3-Set Hit:    {np.mean(top3_hits):.3f}")
        print(f"    Top3-Overlap:    {np.mean(overlaps):.3f}")
        print(f"    Mean Rank:       {np.mean(ranks):.2f}/{len(models)}")

    # Spearman for N-aware strategy
    syn_ranks, real_ranks = [], []
    for ds_res in results.values():
        gen_e2 = e2.get(ds_res["nn_generator"], {})
        n_key = ds_res["closest_N"]
        _, _, syn_etas = get_best_at_N(gen_e2, n_key, models)
        real_mse = ds_res["mse_results"]
        common = [m for m in models if syn_etas.get(m, float("inf")) < 1e6
                  and not np.isnan(real_mse.get(m, float("nan")))]
        if len(common) >= 3:
            sr = [sorted(common, key=lambda m: syn_etas[m]).index(m) for m in common]
            rr = [sorted(common, key=lambda m: real_mse[m]).index(m) for m in common]
            syn_ranks.extend(sr)
            real_ranks.extend(rr)

    rho, p_val = spearmanr(syn_ranks, real_ranks) if len(syn_ranks) >= 5 else (float("nan"), float("nan"))

    summary = {
        "n_datasets": len(results),
        "strategies": {},
    }
    for strategy in ["nmax", "naware", "conservative"]:
        key = f"strategy_{strategy}"
        summary["strategies"][strategy] = {
            "top1_acc": float(np.mean([v[key]["hit1"] for v in results.values()])),
            "top3_acc": float(np.mean([v[key]["hit3"] for v in results.values()])),
            "top3_set_hit": float(np.mean([v[key]["top3_hit"] for v in results.values()])),
            "mean_rank": float(np.mean([v[key]["rank"] for v in results.values()])),
        }
    summary["spearman_rho_naware"] = float(rho) if not np.isnan(rho) else None
    summary["spearman_p_naware"] = float(p_val) if not np.isnan(p_val) else None

    print(f"\n  Spearman ρ (N-aware): {rho:.3f} (p={p_val:.3f})")
    print(f"  Total time: {(time.time()-t_start)/60:.1f} min")

    with open(out_dir / "results.json", "w") as f:
        json.dump({"datasets": results, "summary": summary}, f, indent=2)
    print(f"  Saved → {out_dir}/results.json")


if __name__ == "__main__":
    main()
