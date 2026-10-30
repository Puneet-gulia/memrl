"""Visualization utilities for MemRL experiment results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_learning_curve(
    history: dict,
    title: str = "Q-Learning Training Curve",
    save_path: Optional[str] = None,
    window: int = 50,
) -> plt.Figure:
    """Plot episode rewards over training with a moving average."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    rewards = np.array(history["episode_rewards"])
    epsilons = np.array(history["epsilons"])

    # ── Reward curve ──
    ax = axes[0, 0]
    ax.plot(rewards, alpha=0.3, color="steelblue", linewidth=0.5)
    if len(rewards) >= window:
        ma = np.convolve(rewards, np.ones(window) / window, mode="valid")
        ax.plot(range(window - 1, len(rewards)), ma, color="darkblue",
                linewidth=2, label=f"{window}-ep moving avg")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode Reward")
    ax.set_title("Episode Rewards")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── Epsilon decay ──
    ax = axes[0, 1]
    ax.plot(epsilons, color="orange", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon")
    ax.set_title("Exploration Rate (ε) Decay")
    ax.grid(True, alpha=0.3)

    # ── Eval rewards ──
    ax = axes[1, 0]
    if history.get("eval_rewards"):
        eval_x = np.arange(len(history["eval_rewards"])) * (len(rewards) // max(1, len(history["eval_rewards"])))
        ax.plot(eval_x, history["eval_rewards"], "o-", color="green",
                linewidth=2, markersize=6)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Eval Reward")
        ax.set_title("Evaluation Reward")
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No eval data", ha="center", va="center",
                transform=ax.transAxes)

    # ── TD errors ──
    ax = axes[1, 1]
    if history.get("td_errors"):
        td = np.array(history["td_errors"])
        ax.plot(td, alpha=0.5, color="red", linewidth=0.5)
        if len(td) >= window:
            ma = np.convolve(td, np.ones(window) / window, mode="valid")
            ax.plot(range(window - 1, len(td)), ma, color="darkred",
                    linewidth=2, label=f"{window}-ep moving avg")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Mean |TD Error|")
        ax.set_title("TD Error")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_baseline_comparison(
    df: pd.DataFrame,
    metric: str = "total_reward_mean",
    title: str = "Baseline Comparison",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Bar chart comparing strategies on a given metric."""
    fig, ax = plt.subplots(figsize=(12, 6))

    if metric not in df.columns:
        # Try without _mean suffix
        metric_base = metric.replace("_mean", "")
        if f"{metric_base}_mean" in df.columns:
            metric = f"{metric_base}_mean"
        else:
            raise ValueError(f"Metric {metric} not in DataFrame columns: {list(df.columns)}")

    std_col = metric.replace("_mean", "_std")
    has_std = std_col in df.columns

    strategies = df["strategy"].tolist()
    values = df[metric].tolist()
    errors = df[std_col].tolist() if has_std else None

    colors = sns.color_palette("husl", len(strategies))
    bars = ax.bar(strategies, values, yerr=errors, capsize=5, color=colors,
                  edgecolor="black", linewidth=0.5)

    # Highlight MemRL
    for i, s in enumerate(strategies):
        if "memrl" in s.lower():
            bars[i].set_edgecolor("red")
            bars[i].set_linewidth(2)

    ax.set_xlabel("Strategy", fontsize=12)
    ax.set_ylabel(metric.replace("_", " ").title(), fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_multi_metric_comparison(
    df: pd.DataFrame,
    metrics: list[str] | None = None,
    title: str = "Strategy Comparison — Multiple Metrics",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Multi-panel comparison of strategies across metrics."""
    if metrics is None:
        metrics = [
            "total_reward_mean",
            "task_success_rate_mean",
            "avg_memory_utilisation_mean",
            "retrieval_precision_mean",
        ]

    # Filter to existing metrics
    metrics = [m for m in metrics if m in df.columns]
    n = len(metrics)
    if n == 0:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No metrics available", ha="center", va="center")
        return fig

    fig, axes = plt.subplots(1, n, figsize=(5 * n, 6))
    if n == 1:
        axes = [axes]

    strategies = df["strategy"].tolist()
    colors = sns.color_palette("husl", len(strategies))

    for ax, metric in zip(axes, metrics):
        values = df[metric].tolist()
        std_col = metric.replace("_mean", "_std")
        errors = df[std_col].tolist() if std_col in df.columns else None

        bars = ax.bar(strategies, values, yerr=errors, capsize=4,
                      color=colors, edgecolor="black", linewidth=0.5)

        for i, s in enumerate(strategies):
            if "memrl" in s.lower():
                bars[i].set_edgecolor("red")
                bars[i].set_linewidth(2)

        ax.set_title(metric.replace("_mean", "").replace("_", " ").title(),
                     fontsize=11)
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.grid(True, alpha=0.3, axis="y")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_capacity_sweep(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot performance across memory capacities."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Memory Capacity Sweep", fontsize=14, fontweight="bold")

    strategies = df["strategy"].unique()
    capacities = sorted(df["capacity"].unique())
    colors = sns.color_palette("husl", len(strategies))

    for metric, ax, ylabel in zip(
        ["total_reward_mean", "task_success_rate_mean", "avg_memory_utilisation_mean"],
        axes,
        ["Total Reward", "Task Success Rate", "Avg Memory Utilisation"],
    ):
        if metric not in df.columns:
            continue
        for i, strat in enumerate(strategies):
            subset = df[df["strategy"] == strat].sort_values("capacity")
            if len(subset) == 0:
                continue
            style = "-o" if "memrl" in strat.lower() else "--s"
            linewidth = 2.5 if "memrl" in strat.lower() else 1
            ax.plot(subset["capacity"], subset[metric], style,
                    label=strat, color=colors[i % len(colors)],
                    linewidth=linewidth, markersize=6)
        ax.set_xlabel("Memory Capacity")
        ax.set_ylabel(ylabel)
        ax.set_xticks(capacities)
        ax.legend(fontsize=7, loc="best")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_noise_sensitivity(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot performance across noise levels."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Noise Sensitivity Analysis", fontsize=14, fontweight="bold")

    strategies = df["strategy"].unique()
    noise_levels = sorted(df["noise_level"].unique())
    colors = sns.color_palette("husl", len(strategies))

    for metric, ax, ylabel in zip(
        ["total_reward_mean", "task_success_rate_mean"],
        axes,
        ["Total Reward", "Task Success Rate"],
    ):
        if metric not in df.columns:
            continue
        for i, strat in enumerate(strategies):
            subset = df[df["strategy"] == strat].sort_values("noise_level")
            if len(subset) == 0:
                continue
            style = "-o" if "memrl" in strat.lower() else "--s"
            linewidth = 2.5 if "memrl" in strat.lower() else 1
            ax.plot(subset["noise_level"], subset[metric], style,
                    label=strat, color=colors[i % len(colors)],
                    linewidth=linewidth, markersize=6)
        ax.set_xlabel("Noise Level")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7, loc="best")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def generate_results_table(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> str:
    """Generate a formatted results table."""
    cols = [c for c in df.columns if c.endswith("_mean")]
    display_df = df[["strategy"] + cols].copy()

    # Rename columns for display
    display_df.columns = [
        c.replace("_mean", "").replace("_", " ").title()
        for c in display_df.columns
    ]

    # Round
    for c in display_df.columns[1:]:
        display_df[c] = display_df[c].round(3)

    table_str = display_df.to_string(index=False)

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        display_df.to_csv(save_path, index=False)

    return table_str
