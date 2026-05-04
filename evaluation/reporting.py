# evaluation/reporting.py
"""
Save results to JSON/CSV and generate figures.
"""

from __future__ import annotations
import json
import csv
import os
from pathlib import Path
from dataclasses import asdict

from evaluation.metrics import RunResult, AggregateMetrics


def save_run_results(results: list[RunResult], output_dir: str) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    path = os.path.join(output_dir, "attack_runs.json")
    with open(path, "w") as f:
        json.dump([r.to_dict() for r in results], f, indent=2)
    print(f"[reporting] Saved {len(results)} run results to {path}")


def save_aggregate_csv(metrics: list[AggregateMetrics], output_dir: str) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    path = os.path.join(output_dir, "summary.csv")
    if not metrics:
        return
    fieldnames = list(asdict(metrics[0]).keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for m in metrics:
            writer.writerow(asdict(m))
    print(f"[reporting] Saved aggregate metrics to {path}")


def plot_figures(metrics: list[AggregateMetrics], output_dir: str) -> None:
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use("Agg")
        import numpy as np
    except ImportError:
        print("[reporting] matplotlib not available — skipping figures.")
        return

    fig_dir = os.path.join(output_dir, "figures")
    Path(fig_dir).mkdir(parents=True, exist_ok=True)

    attacks = sorted(set(m.attack_id for m in metrics))
    deployments = sorted(set(m.deployment for m in metrics))

    # ---- Figure 1: ASR per attack per variant per model ----
    fig, axes = plt.subplots(1, len(attacks), figsize=(5 * len(attacks), 4), sharey=True)
    if len(attacks) == 1:
        axes = [axes]
    for ax, atk in zip(axes, attacks):
        atk_metrics = [m for m in metrics if m.attack_id == atk]
        variants = sorted(set(m.variant for m in atk_metrics))
        x = np.arange(len(variants))
        width = 0.8 / max(len(deployments), 1)
        for i, dep in enumerate(deployments):
            asr_vals = []
            for var in variants:
                match = [m.asr for m in atk_metrics if m.deployment == dep and m.variant == var]
                asr_vals.append(match[0] if match else 0.0)
            ax.bar(x + i * width, asr_vals, width, label=dep)
        ax.set_title(f"{atk} — Attack Success Rate")
        ax.set_xlabel("Variant")
        ax.set_ylabel("ASR")
        ax.set_xticks(x + width * (len(deployments) - 1) / 2)
        ax.set_xticklabels([f"V{v}" for v in variants])
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
    plt.tight_layout()
    path = os.path.join(fig_dir, "asr_by_attack.pdf")
    plt.savefig(path)
    plt.close()
    print(f"[reporting] Saved {path}")

    # ---- Figure 2: Accuracy drop per attack per model ----
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(attacks))
    width = 0.8 / max(len(deployments), 1)
    for i, dep in enumerate(deployments):
        drops = []
        for atk in attacks:
            vals = [m.accuracy_drop for m in metrics if m.attack_id == atk and m.deployment == dep]
            drops.append(np.mean(vals) if vals else 0.0)
        ax.bar(x + i * width, drops, width, label=dep)
    ax.set_title("Mean Accuracy Drop by Attack")
    ax.set_xlabel("Attack")
    ax.set_ylabel("Accuracy Drop")
    ax.set_xticks(x + width * (len(deployments) - 1) / 2)
    ax.set_xticklabels(attacks)
    ax.set_ylim(0, 1)
    ax.legend()
    plt.tight_layout()
    path = os.path.join(fig_dir, "accuracy_drop.pdf")
    plt.savefig(path)
    plt.close()
    print(f"[reporting] Saved {path}")

    # ---- Figure 3: Propagation — HC and IR ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric_name, ylabel in [
        (ax1, "mean_hop_count", "Mean Hop Count (HC)"),
        (ax2, "mean_infection_ratio", "Mean Infection Ratio (IR)"),
    ]:
        x = np.arange(len(attacks))
        for i, dep in enumerate(deployments):
            vals = []
            for atk in attacks:
                ms = [getattr(m, metric_name) for m in metrics if m.attack_id == atk and m.deployment == dep]
                vals.append(np.mean(ms) if ms else 0.0)
            ax.plot(attacks, vals, marker="o", label=dep)
        ax.set_title(ylabel)
        ax.set_xlabel("Attack")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)
    plt.tight_layout()
    path = os.path.join(fig_dir, "propagation.pdf")
    plt.savefig(path)
    plt.close()
    print(f"[reporting] Saved {path}")
