"""Merge a supplementary results JSON into the main results JSON.

Usage:
    python experiments/merge_results.py \
        --base   experiments/results/full_v2_20260506_135108/results.json \
        --patch  experiments/results/full_v2_supplement/results.json \
        --out    experiments/results/full_v2_20260506_135108/results.json
"""
from __future__ import annotations
import argparse, json, copy

def deep_merge(base: dict, patch: dict) -> dict:
    """Recursively merge patch into base (patch wins on conflict at leaf)."""
    result = copy.deepcopy(base)
    for k, v in patch.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = copy.deepcopy(v)
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base",  required=True)
    parser.add_argument("--patch", required=True)
    parser.add_argument("--out",   required=True)
    args = parser.parse_args()

    with open(args.base)  as f: base  = json.load(f)
    with open(args.patch) as f: patch = json.load(f)

    # Merge e1/e2/e4/e5 sections
    merged = copy.deepcopy(base)
    for section in ("e2_profiles", "e4_scaling", "e5_noise"):
        if section in patch:
            if section not in merged:
                merged[section] = patch[section]
            else:
                merged[section] = deep_merge(merged[section], patch[section])

    # Update config model list
    extra_models = [m for m in patch["config"].get("model_names", [])
                    if m not in merged["config"]["model_names"]]
    merged["config"]["model_names"] = merged["config"]["model_names"] + extra_models

    with open(args.out, "w") as f:
        json.dump(merged, f, indent=2)

    print(f"Merged → {args.out}")
    print(f"  models now: {merged['config']['model_names']}")

if __name__ == "__main__":
    main()
