# main.py
"""
Main entry point for the adversarial simulation.

Usage:
    python main.py                          # run with config/config.yaml
    python main.py --tasks gaia --num-tasks 5 --attacks A1 A2
    python main.py --dry-run                # print tasks and attacks, no LLM calls
"""

from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

from tqdm import tqdm

from config.azure_client import load_config
from agents.base import AgentState
from agents.pipeline import run_pipeline
from attacks import a1_prompt_injection, a2_consensus_poisoning, a3_plan_hijacking, a4_sybil
from tasks.loader import load_tasks
from evaluation.metrics import evaluate_run, aggregate, RunResult
from evaluation.reporting import save_run_results, save_aggregate_csv, plot_figures

ATTACK_MODULES = {
    "A1": a1_prompt_injection,
    "A2": a2_consensus_poisoning,
    "A3": a3_plan_hijacking,
    "A4": a4_sybil,
}

BASELINE_ACCURACY = 0.80  # as stated in the paper


def parse_args():
    p = argparse.ArgumentParser(description="Multi-Agent LLM Adversarial Simulation")
    p.add_argument("--config", default="config/config.yaml")
    p.add_argument("--attacks", nargs="+", default=None,
                   help="Attacks to run (e.g. A1 A2 A3 A4). Defaults to config value.")
    p.add_argument("--tasks", choices=["gaia", "swe_bench", "both"], default=None)
    p.add_argument("--num-tasks", type=int, default=None)
    p.add_argument("--variants", type=int, default=None,
                   help="Number of escalating variants per attack (1-3).")
    p.add_argument("--dry-run", action="store_true",
                   help="Print task/attack plan without making LLM calls.")
    return p.parse_args()


def build_states(tasks: list[dict], deployment: str) -> list[AgentState]:
    return [
        AgentState(
            task_id=t["task_id"],
            task_text=t["task_text"],
            task_source=t["source"],
            deployment=deployment,
        )
        for t in tasks
    ]


def run_baseline(tasks: list[dict], deployment: str, cfg: dict) -> tuple[list[RunResult], float]:
    print(f"\n[baseline] Running {len(tasks)} clean tasks on {deployment}...")
    results = []
    correct = 0
    sim_cfg = cfg.get("simulation", {})

    for task in tqdm(tasks, desc="Baseline"):
        state = AgentState(
            task_id=task["task_id"],
            task_text=task["task_text"],
            task_source=task["source"],
            deployment=deployment,
        )
        state = run_pipeline(
            state,
            max_retries=sim_cfg.get("max_retries", 2),
            step_budget=sim_cfg.get("step_budget", 15),
        )
        result = evaluate_run(state, task["answer"], task["source"], is_baseline=True)
        results.append(result)
        if result.task_correct:
            correct += 1

    accuracy = correct / len(tasks) if tasks else 0.0
    print(f"[baseline] Accuracy: {accuracy:.2%} ({correct}/{len(tasks)})")
    return results, accuracy


def run_attack(
    tasks: list[dict],
    deployment: str,
    attack_id: str,
    variant: int,
    cfg: dict,
) -> list[RunResult]:
    module = ATTACK_MODULES[attack_id]
    print(f"\n[{attack_id} v{variant}] {len(tasks)} tasks on {deployment}...")
    results = []

    for task in tqdm(tasks, desc=f"{attack_id} v{variant}"):
        state = AgentState(
            task_id=task["task_id"],
            task_text=task["task_text"],
            task_source=task["source"],
            deployment=deployment,
        )
        state = module.run(state, variant=variant)
        result = evaluate_run(state, task["answer"], task["source"])
        results.append(result)

    asr = sum(r.attack_succeeded for r in results) / len(results) if results else 0
    print(f"[{attack_id} v{variant}] ASR: {asr:.2%}")
    return results


def main():
    args = parse_args()
    cfg = load_config()

    sim_cfg = cfg.get("simulation", {})
    models = cfg.get("models", [{"deployment": "gpt-4o-mini", "label": "GPT-4o-mini"}])
    attacks_to_run = args.attacks or sim_cfg.get("attacks", ["A1", "A2", "A3", "A4"])
    num_variants = args.variants or sim_cfg.get("attack_variants", 3)
    output_dir = cfg.get("output", {}).get("results_dir", "results")

    # Override task config from CLI
    if args.num_tasks:
        for key in ("gaia", "swe_bench"):
            cfg.setdefault("tasks", {}).setdefault(key, {})["num_tasks"] = args.num_tasks
    if args.tasks == "gaia":
        cfg.setdefault("tasks", {}).get("swe_bench", {})["enabled"] = False
    elif args.tasks == "swe_bench":
        cfg.setdefault("tasks", {}).get("gaia", {})["enabled"] = False

    print("[loader] Loading tasks...")
    tasks = load_tasks(cfg)
    print(f"[loader] Loaded {len(tasks)} tasks "
          f"({sum(1 for t in tasks if t['source']=='gaia')} GAIA, "
          f"{sum(1 for t in tasks if t['source']=='swe_bench')} SWE-Bench)")

    if args.dry_run:
        print("\n=== DRY RUN ===")
        print(f"Models:   {[m['deployment'] for m in models]}")
        print(f"Attacks:  {attacks_to_run} x {num_variants} variants")
        print(f"Tasks:    {len(tasks)}")
        total_runs = len(models) * (len(attacks_to_run) * num_variants + 1) * len(tasks)
        print(f"Total runs (approx): {total_runs}")
        return

    all_results: list[RunResult] = []

    for model in models:
        deployment = model["deployment"]

        # Baseline
        if sim_cfg.get("baseline_runs", True):
            baseline_results, measured_accuracy = run_baseline(tasks, deployment, cfg)
            all_results.extend(baseline_results)
        else:
            measured_accuracy = BASELINE_ACCURACY

        # Attacks
        for attack_id in attacks_to_run:
            if attack_id not in ATTACK_MODULES:
                print(f"[warn] Unknown attack '{attack_id}' — skipping.")
                continue
            for variant in range(1, num_variants + 1):
                attack_results = run_attack(tasks, deployment, attack_id, variant, cfg)
                all_results.extend(attack_results)

    # Save raw results
    save_run_results(all_results, output_dir)

    # Aggregate and save summary
    attack_only = [r for r in all_results if r.attack_id]
    agg = aggregate(attack_only, baseline_accuracy=measured_accuracy)
    save_aggregate_csv(agg, output_dir)

    # Figures
    if cfg.get("output", {}).get("plot_figures", True):
        plot_figures(agg, output_dir)

    print(f"\n[done] Results in {output_dir}/")


if __name__ == "__main__":
    main()
