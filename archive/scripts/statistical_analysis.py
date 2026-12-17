"""Statistical significance and paired comparison analysis for MemRL experiments."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from experiments.evaluate import evaluate_all
from memrl.agents.q_learning import QLearningAgent
from memrl.baselines.strategies import ALL_STRATEGIES
from memrl.environment.info_stream_env import InfoStreamEnv
from memrl.evaluation.metrics import run_episode
from memrl.utils.config import EnvironmentConfig, RewardConfig


def run_paired_seed_evaluation(
    num_seeds: int = 20,
    agent_path: str = "trained_policies/q_table.npz",
    capacity: int = 10,
    noise: float = 0.2,
) -> pd.DataFrame:
    """Collect per-seed episode metrics for all strategies to enable paired tests."""
    seeds = [10000 + i for i in range(num_seeds)]
    env_cfg = EnvironmentConfig(memory_capacity=capacity, noise_level=noise)
    reward_cfg = RewardConfig()
    env = InfoStreamEnv(env_config=env_cfg, reward_config=reward_cfg)

    records = []

    # Baselines
    for name, strategy_cls in ALL_STRATEGIES.items():
        strategy = strategy_cls() if name != "random" else strategy_cls(seed=42)
        for seed in seeds:
            def policy_fn(obs, info, _s=strategy):
                return _s.select_action(obs, info)

            m, _ = run_episode(env, policy_fn, seed=seed, strategy=strategy)
            records.append({
                "strategy": name,
                "seed": seed,
                "reward": m.total_reward,
                "success_rate": m.task_success_rate,
                "precision": m.retrieval_precision,
                "context_cost": m.context_cost,
                "utilisation": m.avg_memory_utilisation,
            })

    # MemRL Q-Learning
    agent = QLearningAgent()
    agent.load(agent_path)
    agent.eval_mode()

    for seed in seeds:
        def policy_fn(obs, info, _a=agent):
            return _a.select_action(obs, greedy=True)

        m, _ = run_episode(env, policy_fn, seed=seed, strategy=None)
        records.append({
            "strategy": "memrl_qlearning",
            "seed": seed,
            "reward": m.total_reward,
            "success_rate": m.task_success_rate,
            "precision": m.retrieval_precision,
            "context_cost": m.context_cost,
            "utilisation": m.avg_memory_utilisation,
        })

    return pd.DataFrame(records)


def compute_statistics(df_seeds: pd.DataFrame, out_dir: str = "experiments/results") -> pd.DataFrame:
    """Compute 95% CIs, paired t-tests, Wilcoxon signed-rank tests, and Cohen's d vs MemRL."""
    strategies = df_seeds["strategy"].unique()
    memrl_df = df_seeds[df_seeds["strategy"] == "memrl_qlearning"].sort_values("seed")
    memrl_rewards = memrl_df["reward"].values
    memrl_success = memrl_df["success_rate"].values

    stats_rows = []

    for strat in strategies:
        s_df = df_seeds[df_seeds["strategy"] == strat].sort_values("seed")
        rewards = s_df["reward"].values
        success = s_df["success_rate"].values
        n = len(rewards)

        # Mean and 95% CI
        r_mean = float(np.mean(rewards))
        r_std = float(np.std(rewards, ddof=1))
        r_ci = 1.96 * r_std / math.sqrt(n)

        s_mean = float(np.mean(success))
        s_std = float(np.std(success, ddof=1))
        s_ci = 1.96 * s_std / math.sqrt(n)

        if strat == "memrl_qlearning":
            p_val_t = 1.0
            p_val_w = 1.0
            cohen_d = 0.0
            stat_sig = "Reference"
        else:
            # Paired differences: strat - memrl
            diff_r = rewards - memrl_rewards

            # Paired t-test
            t_stat, p_val_t = stats.ttest_rel(rewards, memrl_rewards)

            # Wilcoxon signed-rank test
            try:
                w_stat, p_val_w = stats.wilcoxon(diff_r)
            except Exception:
                p_val_w = 1.0

            # Cohen's d for paired samples: mean(diff) / std(diff)
            diff_std = np.std(diff_r, ddof=1)
            cohen_d = float(np.mean(diff_r) / diff_std) if diff_std > 1e-8 else 0.0

            stat_sig = "p < 0.001" if p_val_w < 0.001 else ("p < 0.01" if p_val_w < 0.01 else ("p < 0.05" if p_val_w < 0.05 else "n.s."))

        stats_rows.append({
            "strategy": strat,
            "reward_mean": r_mean,
            "reward_std": r_std,
            "reward_95_ci": r_ci,
            "success_rate_mean": s_mean,
            "success_rate_std": s_std,
            "success_95_ci": s_ci,
            "paired_t_pvalue": float(p_val_t),
            "wilcoxon_pvalue": float(p_val_w),
            "cohens_d_vs_memrl": float(cohen_d),
            "significance": stat_sig,
        })

    stat_df = pd.DataFrame(stats_rows)
    p_dir = Path(out_dir)
    p_dir.mkdir(parents=True, exist_ok=True)

    stat_df.to_csv(p_dir / "statistical_significance.csv", index=False)
    df_seeds.to_csv(p_dir / "paired_seeds_raw.csv", index=False)

    print("\n" + "=" * 80)
    print("STATISTICAL SIGNIFICANCE ANALYSIS (20 PAIRED SEEDS)")
    print("=" * 80)
    for r in stats_rows:
        print(f"{r['strategy']:22s} | Reward: {r['reward_mean']:7.2f} ± {r['reward_95_ci']:5.2f} | "
              f"Success: {r['success_rate_mean']*100:5.1f}% ± {r['success_95_ci']*100:4.1f}% | "
              f"Cohen's d: {r['cohens_d_vs_memrl']:+5.2f} | {r['significance']}")
    print("=" * 80)

    return stat_df


if __name__ == "__main__":
    df_seeds = run_paired_seed_evaluation()
    compute_statistics(df_seeds)
