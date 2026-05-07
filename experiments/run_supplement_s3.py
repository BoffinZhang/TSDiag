"""
S3: E7 — Capability Fingerprint Model Selection
Uses catch22 feature nearest-neighbor matching to predict the best model for
held-out test generators from training generator diagnostics.
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tsdiag.generators.arma import AR
from tsdiag.generators.sde import OrnsteinUhlenbeck
from tsdiag.generators.long_memory import FractionalBrownianMotion, ARFIMA
from tsdiag.generators.chaos import LogisticMap, MackeyGlass
from tsdiag.generators.gp_kernel import KernelSynth
from tsdiag.generators.nonstationary import ChangePoint
from tsdiag.diagnose.features import catch22_features
from tsdiag.diagnose.error_decompose import decompose_errors

from tsdiag.models.linear import LinearRegressionModel, DLinearModel
from tsdiag.models.patchtst import PatchTSTModel
from tsdiag.models.nbeats import NBEATSModel
from tsdiag.models.nbeats import NHiTSModel
from tsdiag.models.itransformer import iTransformerModel
from tsdiag.models.mamba_model import MambaModel

HORIZON = 24
CONTEXT_LEN = max(HORIZON * 5, 50)
N_SEEDS = 5
N_EVAL = 2000

# ── Training generators (from main experiment E2) ─────────────────────────────
TRAIN_GENERATORS = {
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

# ── Test generators (held-out parameter variants) ─────────────────────────────
TEST_GENERATORS = {
    "AR_phi09":     AR(phi=[0.9], sigma=1.0),
    "AR_phi03":     AR(phi=[0.3], sigma=1.0),
    "OU_fast":      OrnsteinUhlenbeck(theta=5.0, mu=0.0, sigma=1.0, dt=0.01),
    "fBm_H06":      FractionalBrownianMotion(hurst=0.6),
    "fBm_H09":      FractionalBrownianMotion(hurst=0.9),
    "Logistic_r38": LogisticMap(r=3.8),
    "MG_tau30":     MackeyGlass(beta=0.2, gamma=0.1, tau=30),
    "ARFIMA_d04":   ARFIMA(d=0.4, sigma=1.0),
    "ChangePoint2": ChangePoint(
        base_factory=lambda **kw: AR(**kw),
        change_times=[0.33, 0.67],
        param_changes=[{"phi": [0.1], "sigma": 1.0},
                       {"phi": [0.8], "sigma": 1.0},
                       {"phi": [0.95], "sigma": 1.0}],
    ),
    "GP_RBF2":      KernelSynth(max_kernels=2),
}

MODEL_FACTORIES = {
    "LinearReg":    lambda: LinearRegressionModel(horizon=HORIZON),
    "DLinear":      lambda: DLinearModel(horizon=HORIZON),
    "PatchTST":     lambda: PatchTSTModel(horizon=HORIZON, context_len=0,
                                          d_model=64, n_heads=4, n_layers=2, epochs=30),
    "NBEATS":       lambda: NBEATSModel(horizon=HORIZON, epochs=30),
    "NHiTS":        lambda: NHiTSModel(horizon=HORIZON, epochs=30),
    "iTransformer": lambda: iTransformerModel(horizon=HORIZON, epochs=30),
    "Mamba":        lambda: MambaModel(horizon=HORIZON, epochs=30),
}


def extract_catch22_mean(generator, n: int = 200, seed: int = 0) -> np.ndarray:
    """Generate n series and return mean catch22 feature vector (22-dim)."""
    x, _ = generator.sample(n=n, T=CONTEXT_LEN, rng=np.random.default_rng(seed))
    feats = []
    for i in range(n):
        series = x[i, :, 0]  # univariate
        f = catch22_features(series)
        feats.append(f if isinstance(f, np.ndarray) else list(f.values()))
    arr = np.array(feats, dtype=np.float64)
    # Replace NaN/Inf with 0
    arr = np.where(np.isfinite(arr), arr, 0.0)
    return arr.mean(axis=0)


def run_eta(mf, generator) -> float:
    ctx_len = CONTEXT_LEN
    T_total = ctx_len + HORIZON
    rng_test = np.random.default_rng(9999)
    x_test_full, _ = generator.sample(n=500, T=T_total, rng=rng_test)
    X_test = x_test_full[:, :ctx_len, :]
    y_test = x_test_full[:, ctx_len:, :]

    def _train(X_tr, y_tr, seed):
        m = mf(); m.fit(X_tr, y_tr, seed=seed); return m
    def _eval(model, _):
        return float(np.mean((model.predict(X_test) - y_test) ** 2))

    decomps = decompose_errors(
        train_fn=_train, eval_fn=_eval, generator=generator,
        horizon=HORIZON, n_grid=[N_EVAL], n_seeds=N_SEEDS,
        rng=np.random.default_rng(42))
    d = decomps[N_EVAL]
    return (d.total - d.irreducible) / max(d.irreducible, 1e-8)


def main():
    os.makedirs("experiments/results/supplement_s3_e7", exist_ok=True)
    out_dir = "experiments/results/supplement_s3_e7"
    t_start = time.time()
    results = {}

    # ── Step 1: Extract catch22 features for training generators ─────────────
    print("=== Step 1: catch22 features for training generators ===")
    train_features = {}
    for name, gen in TRAIN_GENERATORS.items():
        phi = extract_catch22_mean(gen, n=200, seed=1)
        train_features[name] = phi
        print(f"  {name}: φ shape={phi.shape}")

    # ── Step 2: Load η from main E2 results ──────────────────────────────────
    print("\n=== Step 2: Load η from E2 results ===")
    e2_path = "experiments/results/full_v2_20260506_135108/results.json"
    with open(e2_path) as f:
        e2_data = json.load(f)
    e2 = e2_data.get("e2_profiles", {})

    # For each training generator, find best model by η at N_max
    train_best_model = {}
    train_eta_table = {}
    for gen_name in TRAIN_GENERATORS:
        gen_results = e2.get(gen_name, {})
        best_m, best_eta = None, float("inf")
        eta_row = {}
        for model_name in MODEL_FACTORIES:
            r = gen_results.get(model_name, {})
            if "error" in r or not r:
                eta_row[model_name] = float("nan")
                continue
            N_max = str(max(int(k) for k in r))
            eta = r[N_max]["eta"]
            if isinstance(eta, str): eta = float("nan")
            eta_row[model_name] = eta
            if not np.isnan(eta) and eta < best_eta:
                best_eta = eta
                best_m = model_name
        train_best_model[gen_name] = best_m
        train_eta_table[gen_name] = eta_row
        print(f"  {gen_name}: best={best_m} (η={best_eta:.3f})")

    # ── Step 3: For each test generator, find nearest neighbor & run oracle ──
    print("\n=== Step 3: Test generators — NN prediction + oracle ===")
    model_selection_results = {}

    for test_name, test_gen in TEST_GENERATORS.items():
        print(f"\n  [{test_name}]")
        t0 = time.time()

        # catch22 feature
        phi_test = extract_catch22_mean(test_gen, n=200, seed=2)

        # Nearest neighbor in training set
        dists = {}
        phi_arr = np.array(list(train_features.values()))  # (K, 22)
        names = list(train_features.keys())
        # Normalize features
        mu = phi_arr.mean(axis=0); sd = phi_arr.std(axis=0) + 1e-8
        phi_arr_n = (phi_arr - mu) / sd
        phi_test_n = (phi_test - mu) / sd
        dist_vec = np.linalg.norm(phi_arr_n - phi_test_n, axis=1)
        nn_idx = int(np.argmin(dist_vec))
        nn_gen = names[nn_idx]
        predicted_model = train_best_model[nn_gen]
        print(f"    NN train gen: {nn_gen} (dist={dist_vec[nn_idx]:.3f})")
        print(f"    Predicted best model: {predicted_model}")

        # Oracle: run all models on test generator
        print(f"    Running oracle ({len(MODEL_FACTORIES)} models)...")
        oracle_etas = {}
        for mname, mf in MODEL_FACTORIES.items():
            try:
                eta = run_eta(mf, test_gen)
                oracle_etas[mname] = eta
                print(f"      {mname}: η={eta:.3f}")
            except Exception as e:
                oracle_etas[mname] = float("nan")
                print(f"      {mname}: ERROR {e}")

        valid = {k: v for k, v in oracle_etas.items()
                 if not (isinstance(v, float) and np.isnan(v))}
        oracle_best = min(valid, key=valid.get) if valid else None
        oracle_best_eta = valid.get(oracle_best, float("nan"))
        predicted_eta = oracle_etas.get(predicted_model, float("nan"))

        hit = (predicted_model == oracle_best)
        regret = (float(predicted_eta) - float(oracle_best_eta)
                  if not (np.isnan(predicted_eta) or np.isnan(oracle_best_eta)) else float("nan"))
        print(f"    Oracle best: {oracle_best} (η={oracle_best_eta:.3f})")
        print(f"    Hit: {hit}, η-Regret: {regret:.3f}")

        model_selection_results[test_name] = {
            "nn_train_gen": nn_gen,
            "nn_dist": float(dist_vec[nn_idx]),
            "predicted_model": predicted_model,
            "oracle_best_model": oracle_best,
            "oracle_best_eta": float(oracle_best_eta) if not np.isnan(oracle_best_eta) else None,
            "predicted_eta": float(predicted_eta) if not np.isnan(predicted_eta) else None,
            "hit": hit,
            "eta_regret": float(regret) if not np.isnan(regret) else None,
            "all_etas": {k: (float(v) if not np.isnan(v) else None)
                         for k, v in oracle_etas.items()},
        }

        with open(f"{out_dir}/results.json", "w") as f:
            json.dump({
                "train_best_model": train_best_model,
                "train_eta_table": train_eta_table,
                "model_selection": model_selection_results,
            }, f, indent=2)

    # ── Step 4: Aggregate metrics ─────────────────────────────────────────────
    print("\n=== Step 4: Aggregate Metrics ===")
    hits = [v["hit"] for v in model_selection_results.values() if v["hit"] is not None]
    regrets = [v["eta_regret"] for v in model_selection_results.values()
               if v["eta_regret"] is not None]
    top1_acc = np.mean(hits) if hits else float("nan")
    median_regret = float(np.median(regrets)) if regrets else float("nan")
    mean_regret = float(np.mean(regrets)) if regrets else float("nan")
    random_baseline = 1.0 / len(MODEL_FACTORIES)

    print(f"\n  Top-1 Accuracy:    {top1_acc:.3f}  (random baseline: {random_baseline:.3f})")
    print(f"  Median η-Regret:   {median_regret:.3f}")
    print(f"  Mean η-Regret:     {mean_regret:.3f}")
    print(f"  Total time: {(time.time()-t_start)/60:.1f} min")

    # Save final summary
    with open(f"{out_dir}/results.json", "w") as f:
        json.dump({
            "train_best_model": train_best_model,
            "train_eta_table": train_eta_table,
            "model_selection": model_selection_results,
            "summary": {
                "top1_accuracy": float(top1_acc),
                "random_baseline": random_baseline,
                "median_eta_regret": median_regret,
                "mean_eta_regret": mean_regret,
                "n_test_generators": len(TEST_GENERATORS),
                "n_models": len(MODEL_FACTORIES),
            },
        }, f, indent=2)
    print(f"\nSaved → {out_dir}/results.json")


if __name__ == "__main__":
    main()
