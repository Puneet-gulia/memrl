"""Generate publication-ready figures and tables from experiment results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from memrl.evaluation.visualization import (
    plot_baseline_comparison,
    plot_capacity_sweep,
    plot_learning_curve,
    plot_multi_metric_comparison,
    plot_noise_sensitivity,
)

# Style configuration for academic plots
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 14,
})


def generate_all_plots(results_dir: str = "experiments/results"):
    res_path = Path(results_dir)
    plots_dir = res_path / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("Generating academic figures...")

    # 1. Training Curve
    history_file = res_path / "training_history.json"
    if history_file.exists():
        with open(history_file) as f:
            history = json.load(f)
        fig = plot_learning_curve(
            history,
            title="MemRL Q-Learning Convergence Dynamics",
            save_path=str(plots_dir / "learning_curve.png"),
        )
        plt.close(fig)
        print("✓ Saved learning_curve.png")

    # 2. Baseline Comparison
    base_file = res_path / "baseline_comparison.csv"
    if base_file.exists():
        df_base = pd.read_csv(base_file)

        # Total reward comparison
        fig = plot_baseline_comparison(
            df_base,
            metric="total_reward_mean",
            title="Policy Performance: Average Episode Reward (20 Seeds)",
            save_path=str(plots_dir / "baseline_reward.png"),
        )
        plt.close(fig)

        # Multi-metric comparison
        fig = plot_multi_metric_comparison(
            df_base,
            metrics=[
                "total_reward_mean",
                "task_success_rate_mean",
                "avg_memory_utilisation_mean",
                "retrieval_precision_mean",
            ],
            title="Multi-Metric Strategy Comparison under Fixed Capacity (C=10)",
            save_path=str(plots_dir / "baseline_multimetric.png"),
        )
        plt.close(fig)
        print("✓ Saved baseline comparison plots")

    # 3. Capacity Sweep
    cap_file = res_path / "capacity_sweep.csv"
    if cap_file.exists():
        df_cap = pd.read_csv(cap_file)
        fig = plot_capacity_sweep(df_cap, save_path=str(plots_dir / "capacity_sweep.png"))
        plt.close(fig)
        print("✓ Saved capacity_sweep.png")

    # 4. Noise Sensitivity
    noise_file = res_path / "noise_sweep.csv"
    if noise_file.exists():
        df_noise = pd.read_csv(noise_file)
        fig = plot_noise_sensitivity(df_noise, save_path=str(plots_dir / "noise_sensitivity.png"))
        plt.close(fig)
        print("✓ Saved noise_sensitivity.png")

    # 5. Reward Sensitivity Plot
    reward_file = res_path / "reward_sweep.csv"
    if reward_file.exists():
        df_reward = pd.read_csv(reward_file)
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(
            data=df_reward,
            x="reward_config",
            y="total_reward_mean",
            hue="strategy",
            ax=ax,
            palette="tab10",
        )
        ax.set_title("Reward Sensitivity Across Cost Regimes", fontweight="bold")
        ax.set_xlabel("Reward Configuration")
        ax.set_ylabel("Mean Episode Reward")
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        fig.savefig(str(plots_dir / "reward_sensitivity.png"), dpi=150)
        plt.close(fig)
        print("✓ Saved reward_sensitivity.png")

    print(f"All figures successfully generated in {plots_dir}")


if __name__ == "__main__":
    generate_all_plots()
