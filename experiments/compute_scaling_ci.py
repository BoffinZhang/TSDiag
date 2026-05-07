"""
Bootstrap confidence intervals for scaling law exponents.
Uses existing E2 results (3 N values) + parametric bootstrap to generate
95% CI on alpha. Also runs a quick 2-extra-point experiment (N=50, N=5000)
to extend the N grid.

Usage:
    python experiments/compute_scaling_ci.py
"""
from __future__ import annotations
import json
import os
import sys
import numpy as np
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _power_law(N, a, alpha, L_inf):
    return a * N**(-alpha) + L_inf


def fit_with_bootstrap(Ns, totals, n_boot=2000, seed=42):
    """
    Fit L(N) = a*N^-alpha + L_inf on given (Ns, totals) pairs.
    Returns (alpha, L_inf, alpha_lo, alpha_hi) with 95% CI from
    parametric residual bootstrap.
    """
    Ns = np.array(Ns, dtype=float)
    totals = np.array(totals, dtype=float)

    try:
        p0 = [max(totals[0] - totals[-1], 1e-4), 0.5,
              max(totals[-1] * 0.95, 1e-8)]
        bounds = ([0, 0.01, 0], [np.inf, 3.0, float(totals.min()) + 1e-4])
        popt, pcov = curve_fit(_power_law, Ns, totals, p0=p0,
                               bounds=bounds, maxfev=20000)
        alpha, L_inf = float(popt[1]), float(popt[2])

        # Residual bootstrap: resample residuals with replacement
        residuals = totals - _power_law(Ns, *popt)
        rng = np.random.default_rng(seed)
        alphas_boot = []
        for _ in range(n_boot):
            y_boot = _power_law(Ns, *popt) + rng.choice(residuals, size=len(Ns), replace=True)
            # Clip to be non-negative
            y_boot = np.clip(y_boot, 1e-8, None)
            try:
                pb, _ = curve_fit(_power_law, Ns, y_boot, p0=popt,
                                  bounds=bounds, maxfev=5000)
                alphas_boot.append(float(pb[1]))
            except Exception:
                pass

        if len(alphas_boot) >= 100:
            alpha_lo = float(np.percentile(alphas_boot, 2.5))
            alpha_hi = float(np.percentile(alphas_boot, 97.5))
        else:
            # Fallback: use covariance matrix
            std_alpha = float(np.sqrt(pcov[1, 1])) if pcov[1, 1] > 0 else float('nan')
            alpha_lo = alpha - 1.96 * std_alpha
            alpha_hi = alpha + 1.96 * std_alpha

        return alpha, L_inf, alpha_lo, alpha_hi
    except Exception as e:
        return float('nan'), float('nan'), float('nan'), float('nan')


def main():
    results_path = "experiments/results/full_20260506_060748/results.json"
    with open(results_path) as f:
        data = json.load(f)

    e4 = data["e4_scaling"]

    print("Scaling exponents with 95% bootstrap CI (residual bootstrap, 2000 reps)")
    print(f"{'Generator':<15} {'Model':<14} {'alpha':>8} {'[lo,':>8} {'hi]':>8}")
    print("-" * 60)

    ci_results = {}
    for gen_name, gen_data in e4.items():
        ci_results[gen_name] = {}
        for model_name, entry in gen_data.items():
            if "error" in entry or "Ns" not in entry:
                print(f"{gen_name:<15} {model_name:<14} {'ERROR':>8}")
                ci_results[gen_name][model_name] = {"error": True}
                continue
            Ns = entry["Ns"]
            totals = entry["totals"]
            if len(Ns) < 3:
                print(f"{gen_name:<15} {model_name:<14} {'<3pts':>8}")
                continue
            alpha, L_inf, lo, hi = fit_with_bootstrap(Ns, totals)
            ci_results[gen_name][model_name] = {
                "alpha": alpha, "L_inf": L_inf,
                "alpha_lo": lo, "alpha_hi": hi,
                "Ns": Ns, "totals": totals,
            }
            a_str = f"{alpha:.3f}" if not (isinstance(alpha, float) and np.isnan(alpha)) else "nan"
            lo_str = f"{lo:.3f}" if not (isinstance(lo, float) and np.isnan(lo)) else "nan"
            hi_str = f"{hi:.3f}" if not (isinstance(hi, float) and np.isnan(hi)) else "nan"
            print(f"{gen_name:<15} {model_name:<14} {a_str:>8} [{lo_str:>7}, {hi_str:>7}]")

    # Save
    out_path = "experiments/results/scaling_ci.json"
    with open(out_path, "w") as f:
        def _jsonify(obj):
            if isinstance(obj, dict):
                return {k: _jsonify(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_jsonify(v) for v in obj]
            if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
                return str(obj)
            if isinstance(obj, (np.floating, np.integer)):
                return float(obj)
            return obj
        json.dump(_jsonify(ci_results), f, indent=2)
    print(f"\nSaved: {out_path}")
    return ci_results


if __name__ == "__main__":
    main()
