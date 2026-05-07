"""
S1: Colored Noise & Heavy-Tail Noise Experiment
Validates H4 (colored noise degrades more than white noise) and H5 (heavy-tailed
noise shifts the collapse SNR upward).
"""
from __future__ import annotations
import json, os, sys, time
from datetime import datetime
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tsdiag.generators.arma import AR
from tsdiag.generators.long_memory import FractionalBrownianMotion
from tsdiag.diagnose.error_decompose import decompose_errors
from tsdiag.transforms.noise import AddGaussian, ColoredNoise, AddStudentT

from tsdiag.models.linear import LinearRegressionModel, DLinearModel
from tsdiag.models.patchtst import PatchTSTModel
from tsdiag.models.nbeats import NBEATSModel
from tsdiag.models.mamba_model import MambaModel

HORIZON = 24
CONTEXT_LEN = max(HORIZON * 5, 50)
N_FIXED = 2000
N_SEEDS = 5
SNR_LEVELS = [-5, 0, 5, 10, 20]

GENERATORS = {
    "AR1":     AR(phi=[0.7], sigma=1.0),
    "fBm_H08": FractionalBrownianMotion(hurst=0.8),
}
MODELS = {
    "LinearReg": lambda: LinearRegressionModel(horizon=HORIZON),
    "DLinear":   lambda: DLinearModel(horizon=HORIZON),
    "PatchTST":  lambda: PatchTSTModel(horizon=HORIZON, context_len=0,
                                        d_model=64, n_heads=4, n_layers=2, epochs=30),
    "NBEATS":    lambda: NBEATSModel(horizon=HORIZON, epochs=30),
    "Mamba":     lambda: MambaModel(horizon=HORIZON, epochs=30),
}
NOISE_TYPES = {
    "White":     lambda snr: AddGaussian(snr_db=snr),
    "Pink":      lambda snr: ColoredNoise(snr_db=snr, alpha=1.0),
    "Red":       lambda snr: ColoredNoise(snr_db=snr, alpha=2.0),
    "StudentT3": lambda snr: AddStudentT(snr_db=snr, df=3.0),
}


def run_cell(model_factory, generator, noise_obj):
    ctx_len = CONTEXT_LEN
    T_total = ctx_len + HORIZON
    n_test = 500

    rng_test = np.random.default_rng(9999)
    x_test_full, _ = generator.sample(n=n_test, T=T_total, rng=rng_test)
    if noise_obj is not None:
        x_test_full = noise_obj(x_test_full, np.random.default_rng(888))
    X_test = x_test_full[:, :ctx_len, :]
    y_test = x_test_full[:, ctx_len:, :]

    def _train_fn(X_tr, y_tr, seed):
        if noise_obj is not None:
            X_tr = noise_obj(X_tr, np.random.default_rng(seed + 77))
        m = model_factory()
        m.fit(X_tr, y_tr, seed=seed)
        return m

    def _eval_fn(model, _):
        y_hat = model.predict(X_test)
        return float(np.mean((y_hat - y_test) ** 2))

    decomps = decompose_errors(
        train_fn=_train_fn, eval_fn=_eval_fn,
        generator=generator, horizon=HORIZON,
        n_grid=[N_FIXED], n_seeds=N_SEEDS,
        rng=np.random.default_rng(42),
    )
    d = decomps[N_FIXED]
    return {
        "total": d.total, "irreducible": d.irreducible,
        "approximation": d.approximation, "estimation": d.estimation,
        "optimization": d.optimization,
        "eta": (d.total - d.irreducible) / max(d.irreducible, 1e-8),
    }


def main():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = f"experiments/results/supplement_s1_noise_{ts}"
    os.makedirs(out_dir, exist_ok=True)
    results = {}
    t0_total = time.time()

    for gen_name, generator in GENERATORS.items():
        results[gen_name] = {}
        for model_name, mfactory in MODELS.items():
            results[gen_name][model_name] = {}
            for noise_name, noise_factory in NOISE_TYPES.items():
                results[gen_name][model_name][noise_name] = {}
                for snr in SNR_LEVELS + [float("inf")]:
                    t0 = time.time()
                    noise_obj = noise_factory(snr) if np.isfinite(snr) else None
                    try:
                        r = run_cell(mfactory, generator, noise_obj)
                        results[gen_name][model_name][noise_name][str(snr)] = r
                        print(f"  {gen_name} x {model_name} x {noise_name} SNR={snr:5}: "
                              f"η={r['eta']:.3f} ({time.time()-t0:.1f}s)")
                    except Exception as e:
                        results[gen_name][model_name][noise_name][str(snr)] = {"error": str(e)}
                        print(f"  ERROR: {gen_name} x {model_name} x {noise_name} SNR={snr}: {e}")
                # save checkpoint
                with open(f"{out_dir}/results.json", "w") as f:
                    json.dump(_jsonify(results), f, indent=2)

    print(f"\nTotal: {(time.time()-t0_total)/60:.1f} min → {out_dir}/results.json")


def _jsonify(obj):
    if isinstance(obj, dict): return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, list): return [_jsonify(v) for v in obj]
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)): return str(obj)
    return obj


if __name__ == "__main__":
    main()
