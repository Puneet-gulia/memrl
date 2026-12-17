"""Primary MemRL retrieval update from MemTensor/MemRL.

The benchmark runners call ``MemoryService.retrieve_query`` and
``MemoryService.update_values`` (``configs`` algorithm ``rl``). That path is
the method integrated here. ``ValueAwareSelector``, which sorts by Q alone,
is an older helper and is not the runner path. LifelongAgentBench can also
enable ``update_values_chain_mdp``; that multi-step variant is not the
default and is not implemented.

``retrieve_query`` (memory_service.py):

1. Cosine similarity against stored memory keys.
2. Drop keys below ``sim_threshold``, then keep the top ``k`` keys.
3. Read each memory's ``q_value`` (default ``q_init_pos``).
4. Optional recency boost and ``q_floor``.
5. Drop memories with Q below ``q_min_threshold``.
6. ``score = weight_sim * z(similarity) + weight_q * z(Q)``.
   Similarity uses the reference corpus mean/std. Q is z-scored inside the
   candidate list and clipped to [-3, 3]. Q statistics include memories that
   ``q_min_threshold`` later removes, matching the reference loop.
7. With probability ``epsilon``, sample ``topk`` memories; otherwise take the
   highest scores. ``gamma`` defaults to 0, so the backup target is the
   immediate reward.

Q update (``QValueUpdater.update``):

    target = reward + gamma * next_max_q
    q <- (1 - alpha) * q + alpha * target

A successful environment outcome uses ``success_reward`` (+1) and a failed
outcome uses ``failure_reward`` (-1), applied to every memory the selector
returned for that episode. That rule is for a known environment outcome.
Product feedback does not treat a passing test as proof that a retrieved
memory caused the pass; see ``reward_for_signal``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any


@dataclass
class RLConfig:
    """Defaults copied from ``memrl.configs.config.RLConfig`` and ``MemoryService``."""

    epsilon: float = 0.1
    tau: float = 0.35
    alpha: float = 0.3
    gamma: float = 0.0
    q_init_pos: float = 0.0
    q_init_neg: float = 0.0
    q_floor: float | None = None
    success_reward: float = 1.0
    failure_reward: float = -1.0
    sim_threshold: float = 0.5
    topk: int = 5
    candidate_k: int = 50
    novelty_threshold: float = 0.85
    recency_boost: float = 0.0
    reward_merge_gain: float = 0.1
    q_min_threshold: float = -0.8
    weight_sim: float = 0.5
    weight_q: float = 0.5
    sim_norm_mean: float = 0.1856827586889267
    sim_norm_std: float = 0.09407906234264374
    use_z_score_normalization: bool = True


def cosine(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left)) or 1e-8
    right_norm = math.sqrt(sum(b * b for b in right)) or 1e-8
    return dot / (left_norm * right_norm)


def normalize_similarity(sim: float, cfg: RLConfig) -> float:
    if not cfg.use_z_score_normalization:
        return float(sim)
    std = cfg.sim_norm_std if cfg.sim_norm_std and cfg.sim_norm_std > 1e-9 else 1.0
    return (float(sim) - cfg.sim_norm_mean) / std


def normalize_q(q: float, mean: float, std: float, cfg: RLConfig) -> float:
    if not cfg.use_z_score_normalization:
        return float(q)
    scale = std if std and std > 1e-9 else 1.0
    z = (float(q) - mean) / scale
    return max(min(z, 3.0), -3.0)


def q_learning_update(
    old_q: float,
    reward: float,
    cfg: RLConfig,
    *,
    next_max_q: float | None = None,
    old_ma: float = 0.0,
    visits: int = 0,
) -> tuple[float, int, float]:
    """One-step tabular update used by ``QValueUpdater.update``."""
    target = float(reward) + (cfg.gamma * float(next_max_q or 0.0))
    new_q = (1.0 - cfg.alpha) * float(old_q) + cfg.alpha * target
    if cfg.q_floor is not None:
        new_q = max(float(cfg.q_floor), float(new_q))
    reward_ma = (1.0 - cfg.alpha) * float(old_ma) + cfg.alpha * float(reward)
    return float(new_q), int(visits) + 1, float(reward_ma)


def environment_reward(success: bool, cfg: RLConfig) -> float:
    """Reward assigned by ``MemoryService.update_values``."""
    return cfg.success_reward if success else cfg.failure_reward


def reward_for_signal(signal: str, cfg: RLConfig) -> tuple[str, float | None]:
    """Map a product signal onto the same Q update with an explicit reliability.

    Direct signals use the environment reward unchanged. Indirect signals use
    ``reward_merge_gain`` (the reference weight for attributing an outcome to
    a related memory) so a passing test cannot move Q as if that memory had
    been shown to cause the pass. ``reused`` is not a reference signal; it is
    recorded as the same weak positive attribution.
    """
    if signal == "useful":
        return "direct", cfg.success_reward
    if signal in {"not_useful", "superseded"}:
        return "direct", cfg.failure_reward
    if signal in {"task_success", "reused"}:
        return "indirect", cfg.success_reward * cfg.reward_merge_gain
    if signal == "task_failure":
        return "indirect", cfg.failure_reward * cfg.reward_merge_gain
    return "unmapped", None


def _pstdev(values: list[float]) -> float:
    if len(values) <= 1:
        return 1.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return math.sqrt(variance)


def select_memrl(
    candidates: list[dict[str, Any]],
    cfg: RLConfig,
    rng: random.Random | None = None,
    *,
    epsilon: float | None = None,
) -> dict[str, Any]:
    """Score a similarity-filtered candidate pool and select ``topk`` memories."""
    generator = rng or random.Random()
    explore_epsilon = cfg.epsilon if epsilon is None else epsilon
    if not candidates:
        return {"selected": [], "candidates": [], "simmax": 0.0, "explore": False}

    enriched: list[dict[str, Any]] = []
    q_values: list[float] = []
    simmax = 0.0
    for candidate in candidates:
        sim = float(candidate.get("similarity") or 0.0)
        simmax = max(simmax, sim)
        q = candidate.get("q_estimate", cfg.q_init_pos)
        try:
            q = float(q)
        except (TypeError, ValueError):
            q = cfg.q_init_pos
        if cfg.recency_boost > 0 and candidate.get("last_used_at"):
            stamp = str(candidate.get("last_used_at"))
            if len(stamp) >= 10:
                q = q + cfg.recency_boost
        if cfg.q_floor is not None:
            q = max(float(cfg.q_floor), q)
        local = dict(candidate)
        local["q_estimate"] = q
        local["similarity"] = sim
        enriched.append(local)
        q_values.append(q)

    eligible = [item for item in enriched if item["q_estimate"] >= cfg.q_min_threshold]
    if not eligible:
        return {"selected": [], "candidates": [], "simmax": simmax, "explore": False}

    mean_q = sum(q_values) / len(q_values) if q_values else 0.0
    std_q = _pstdev(q_values)
    for item in eligible:
        sim_z = normalize_similarity(item["similarity"], cfg)
        q_z = normalize_q(item["q_estimate"], mean_q, std_q, cfg)
        item["similarity_z"] = sim_z
        item["q_z"] = q_z
        item["score"] = sim_z * cfg.weight_sim + q_z * cfg.weight_q
    ranked = sorted(eligible, key=lambda item: item["score"], reverse=True)
    topk = min(cfg.topk, len(ranked))
    explore = generator.random() < explore_epsilon
    if explore:
        selected = generator.sample(ranked, topk)
    else:
        selected = ranked[:topk]
    return {"selected": selected, "candidates": ranked, "simmax": simmax, "explore": explore}


def similarity_pool(
    scored: list[dict[str, Any]],
    cfg: RLConfig,
    *,
    threshold: float | None,
) -> tuple[list[dict[str, Any]], float]:
    """Stage-1 filter: optional cosine cutoff, then top ``candidate_k``."""
    if not scored:
        return [], 0.0
    simmax = max(float(item.get("similarity") or 0.0) for item in scored)
    pool = list(scored)
    if threshold is not None:
        pool = [item for item in pool if float(item.get("similarity") or 0.0) >= threshold]
    pool.sort(key=lambda item: float(item.get("similarity") or 0.0), reverse=True)
    return pool[: cfg.candidate_k], simmax
