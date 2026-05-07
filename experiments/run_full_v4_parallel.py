"""
TSDiag Full v4 — Multi-GPU Parallel Launcher
=============================================
Splits 18 models across 8 GPUs, running one model per GPU concurrently.
Each worker process handles all 8 generators for its assigned models.

Usage:
    python experiments/run_full_v4_parallel.py [--resume DIR] [--experiments e2,e5]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import subprocess
from datetime import datetime
from pathlib import Path
from typing import List

# 18 models split across 8 GPUs (roughly balanced by compute cost)
# Lighter models grouped together, heavier models get their own GPU
GPU_MODEL_ASSIGNMENTS = {
    0: ["LinearReg", "DLinear", "TimeKAN"],       # Light models
    1: ["NBEATS", "NHiTS"],                        # MLP family
    2: ["PatchTST", "Autoformer"],                 # Transformer
    3: ["iTransformer", "TSMixer"],                # Transformer/Mixer
    4: ["Mamba", "S-Mamba"],                       # SSM
    5: ["TimeMixer", "SegRNN"],                    # Mixer/Hybrid
    6: ["PaiFilter", "TexFilter", "CATS"],         # Filter/Hybrid (lighter)
    7: ["TimesNet", "Chronos-tiny"],               # Hybrid/Foundation
}

EXPERIMENTS_DIR = Path(__file__).parent
PROJECT_ROOT = EXPERIMENTS_DIR.parent


def launch_worker(gpu_id: int, models: List[str], out_dir: str,
                  resume_dir: str = None, experiments: str = "e2,e5"):
    """Launch a worker process for specific models on a specific GPU."""
    model_str = ",".join(models)
    cmd = [
        "conda", "run", "-n", "llm", "--no-banner",
        "python", str(EXPERIMENTS_DIR / "run_full_v4.py"),
        "--device", f"cuda:{gpu_id}",
        "--models", model_str,
        "--experiments", experiments,
    ]
    if resume_dir:
        # Each GPU saves to its own sub-directory
        worker_dir = os.path.join(out_dir, f"gpu{gpu_id}")
        if os.path.exists(os.path.join(worker_dir, "results.json")):
            cmd.extend(["--resume", worker_dir])
        else:
            os.makedirs(worker_dir, exist_ok=True)
            # Initialize with empty results
            init_results = {}
            with open(os.path.join(worker_dir, "results.json"), "w") as f:
                json.dump(init_results, f)
            cmd.extend(["--resume", worker_dir])
    else:
        worker_dir = os.path.join(out_dir, f"gpu{gpu_id}")
        os.makedirs(worker_dir, exist_ok=True)
        init_results = {}
        with open(os.path.join(worker_dir, "results.json"), "w") as f:
            json.dump(init_results, f)
        cmd.extend(["--resume", worker_dir])

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    log_path = os.path.join(worker_dir, "worker.log")
    print(f"  GPU {gpu_id}: {models} → {log_path}")

    log_f = open(log_path, "w")
    proc = subprocess.Popen(
        cmd,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
        cwd=str(PROJECT_ROOT),
    )
    return proc, log_f, worker_dir


def merge_results(out_dir: str, num_gpus: int = 8):
    """Merge all per-GPU results into a single results.json."""
    merged = {"config": {}, "e2_profiles": {}, "e5_noise": {}}

    for gpu_id in range(num_gpus):
        worker_dir = os.path.join(out_dir, f"gpu{gpu_id}")
        results_path = os.path.join(worker_dir, "results.json")
        if not os.path.exists(results_path):
            continue
        with open(results_path) as f:
            data = json.load(f)

        # Merge E2
        e2 = data.get("e2_profiles", {})
        for gen, models in e2.items():
            if not isinstance(models, dict):
                continue
            if gen not in merged["e2_profiles"]:
                merged["e2_profiles"][gen] = {}
            for model, vals in models.items():
                if isinstance(vals, dict) and vals:
                    merged["e2_profiles"][gen][model] = vals

        # Merge E5
        e5 = data.get("e5_noise", {})
        for gen, models in e5.items():
            if not isinstance(models, dict):
                continue
            if gen not in merged["e5_noise"]:
                merged["e5_noise"][gen] = {}
            for model, vals in models.items():
                if isinstance(vals, dict) and vals:
                    merged["e5_noise"][gen][model] = vals

        # Merge config (take last)
        if "config" in data:
            merged["config"].update(data["config"])

    # Save merged
    merged_path = os.path.join(out_dir, "results_merged.json")
    with open(merged_path, "w") as f:
        json.dump(merged, f, indent=2)

    # Summary
    e2 = merged["e2_profiles"]
    e2_done = sum(1 for g in e2.values() for m in g.values()
                  if isinstance(m, dict) and "error" not in m and m)
    e5 = merged["e5_noise"]
    e5_done = sum(1 for g in e5.values() for m in g.values()
                  if isinstance(m, dict) and "error" not in m and m)

    print(f"\n  Merged results: E2={e2_done}/144, E5={e5_done}/144")
    print(f"  Saved to: {merged_path}")
    return merged


def main():
    parser = argparse.ArgumentParser(description="TSDiag v4 Multi-GPU Parallel Launcher")
    parser.add_argument("--resume", default=None, help="Resume from existing output dir")
    parser.add_argument("--experiments", default="e2,e5", help="e2,e5")
    parser.add_argument("--merge-only", action="store_true", help="Only merge existing results")
    args = parser.parse_args()

    if args.resume:
        out_dir = args.resume
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = str(EXPERIMENTS_DIR / f"results/full_v4_parallel_{ts}")
    os.makedirs(out_dir, exist_ok=True)

    if args.merge_only:
        merge_results(out_dir)
        return

    print(f"TSDiag v4 — Multi-GPU Parallel Execution")
    print(f"  Output: {out_dir}")
    print(f"  Experiments: {args.experiments}")
    print(f"\nLaunching workers on 8 GPUs:")

    t_start = time.time()
    procs = []

    for gpu_id, models in GPU_MODEL_ASSIGNMENTS.items():
        proc, log_f, worker_dir = launch_worker(
            gpu_id, models, out_dir,
            resume_dir=out_dir if args.resume else None,
            experiments=args.experiments,
        )
        procs.append((gpu_id, proc, log_f, models))

    print(f"\n  All {len(procs)} workers launched. Monitoring progress...\n")

    # Monitor progress
    while True:
        time.sleep(60)
        all_done = True
        status_lines = []
        for gpu_id, proc, log_f, models in procs:
            ret = proc.poll()
            worker_dir = os.path.join(out_dir, f"gpu{gpu_id}")
            results_path = os.path.join(worker_dir, "results.json")

            cells_done = 0
            if os.path.exists(results_path):
                try:
                    with open(results_path) as f:
                        data = json.load(f)
                    e2 = data.get("e2_profiles", {})
                    cells_done = sum(1 for g in e2.values() for m in g.values()
                                     if isinstance(m, dict) and "error" not in m and m)
                except:
                    pass

            total_cells = len(models) * 8  # 8 generators
            if ret is None:
                all_done = False
                status_lines.append(
                    f"  GPU {gpu_id}: RUNNING  {cells_done}/{total_cells} cells  {models}")
            else:
                status_lines.append(
                    f"  GPU {gpu_id}: DONE(rc={ret}) {cells_done}/{total_cells} cells  {models}")

        elapsed = time.time() - t_start
        print(f"\n[{elapsed/60:.0f}min elapsed]")
        for line in status_lines:
            print(line)

        if all_done:
            break

    # Close log files
    for _, _, log_f, _ in procs:
        log_f.close()

    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"All workers completed in {elapsed/3600:.1f} hours ({elapsed/60:.0f} min)")

    # Merge results
    print("\nMerging results...")
    merge_results(out_dir)


if __name__ == "__main__":
    main()
