"""PPO memory manager.

The actor chooses ignore or one slot write when a fact arrives. Query steps
are in the trajectory so the critic sees the bank that was just asked, and
they are left out of the actor loss. The ranker and the reward stay in
``MemoryEnv``. The utility estimator, when used, is frozen.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from memrl_v2.bank import Observation, feature_dim, summary_dim
from memrl_v2.config import RunConfig
from memrl_v2.schema import FactEvent, QueryEvent, answers


class _MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


class ActorCritic(nn.Module):
    """Shared slot encoder, per-slot write logits, one ignore logit, one critic."""

    def __init__(self, item_dim: int, summary_size: int, capacity: int, hidden: int):
        super().__init__()
        self.item_dim = item_dim
        self.summary_size = summary_size
        self.capacity = capacity
        self.hidden = hidden
        self.empty_embed = nn.Parameter(torch.zeros(item_dim))
        self.empty_bank = nn.Parameter(torch.zeros(hidden))
        self.encoder = _MLP(item_dim * 2 + summary_size, hidden, hidden)
        self.slot_head = nn.Linear(hidden, 1)
        self.ignore_head = nn.Linear(hidden * 2 + summary_size, 1)
        self.critic = _MLP(hidden * 2 + summary_size, hidden, 1)
        nn.init.orthogonal_(self.slot_head.weight, gain=0.01)
        nn.init.zeros_(self.slot_head.bias)
        nn.init.orthogonal_(self.ignore_head.weight, gain=0.01)
        nn.init.zeros_(self.ignore_head.bias)

    def forward(
        self,
        items: torch.Tensor,
        candidate: torch.Tensor,
        summary: torch.Tensor,
        occupied: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return action logits ``(B, C+1)`` and values ``(B,)``.

        Logit 0 is ignore. Logit ``i+1`` writes slot ``i``. Empty rows use a
        learned embedding and are left out of the pool.
        """
        batch, capacity, width = items.shape
        if capacity != self.capacity or width != self.item_dim:
            raise ValueError(
                f"expected items {(batch, self.capacity, self.item_dim)}, got {tuple(items.shape)}"
            )
        empty = self.empty_embed.view(1, 1, width).expand(batch, capacity, width)
        rows = torch.where(occupied.unsqueeze(-1), items, empty)
        candidate_b = candidate.unsqueeze(1).expand(batch, capacity, width)
        summary_b = summary.unsqueeze(1).expand(batch, capacity, self.summary_size)
        hidden = self.encoder(torch.cat([rows, candidate_b, summary_b], dim=-1))
        mask = occupied.to(dtype=items.dtype)
        counts = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / counts
        empty_pool = self.empty_bank.unsqueeze(0).expand(batch, -1)
        has_resident = occupied.any(dim=1).unsqueeze(-1)
        pool = torch.where(has_resident, pooled, empty_pool)
        candidate_h = self.encoder(torch.cat([candidate, candidate, summary], dim=-1))
        context = torch.cat([pool, candidate_h, summary], dim=-1)
        ignore = self.ignore_head(context)
        slot_logits = self.slot_head(hidden).squeeze(-1)
        logits = torch.cat([ignore, slot_logits], dim=-1)
        value = self.critic(context).squeeze(-1)
        return logits, value


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """GAE with ``V(s_T) = 0``. Returns advantages and discounted returns."""
    length = len(rewards)
    advantages = np.zeros(length, dtype=np.float32)
    last_advantage = 0.0
    next_value = 0.0
    for index in range(length - 1, -1, -1):
        delta = float(rewards[index]) + gamma * next_value - float(values[index])
        last_advantage = delta + gamma * gae_lambda * last_advantage
        advantages[index] = last_advantage
        next_value = float(values[index])
    returns = advantages + values.astype(np.float32)
    return advantages, returns


def ppo_objective(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    entropy: torch.Tensor,
    values: torch.Tensor,
    returns: torch.Tensor,
    is_fact: torch.Tensor,
    clip_eps: float,
    entropy_coef: float,
    value_coef: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clipped actor loss on fact steps, value loss on every step."""
    ratio = torch.exp(logp - old_logp)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    fact = is_fact.bool()
    if bool(fact.any()):
        actor = -torch.min(unclipped, clipped)[fact].mean()
        entropy_term = entropy[fact].mean()
    else:
        actor = logp.sum() * 0.0
        entropy_term = logp.sum() * 0.0
    critic = torch.mean((values - returns) ** 2)
    loss = actor - entropy_coef * entropy_term + value_coef * critic
    return loss, actor, critic


def explained_variance(returns: np.ndarray, values: np.ndarray) -> float:
    variance = float(np.var(returns))
    if variance < 1e-8:
        return 0.0
    return float(1.0 - np.var(returns - values) / variance)


@dataclass
class Rollout:
    items: np.ndarray
    candidate: np.ndarray
    summary: np.ndarray
    occupied: np.ndarray
    actions: np.ndarray
    logp: np.ndarray
    rewards: np.ndarray
    values: np.ndarray
    is_fact: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray
    record_ids: np.ndarray
    times: np.ndarray
    entropy: np.ndarray


class PPOAgent:
    """One policy. ``with_utility`` selects the observation width."""

    def __init__(self, cfg: RunConfig, with_utility: bool, estimator=None):
        if with_utility and estimator is None:
            raise ValueError("the with-utility policy needs a frozen utility estimator")
        self.cfg = cfg
        self.with_utility = with_utility
        self.estimator = estimator
        self.base_dim = feature_dim()
        self.item_dim = self.base_dim + (2 if with_utility else 0)
        self.summary_size = summary_dim()
        if estimator is not None:
            estimator.model.eval()
            for parameter in estimator.model.parameters():
                parameter.requires_grad_(False)
        self.net = ActorCritic(
            self.item_dim, self.summary_size, cfg.memory_capacity, cfg.hidden_size
        )
        self.net.to(torch.device("cpu"))
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.ppo_lr)

    def utility_checksum(self) -> float | None:
        if self.estimator is None:
            return None
        total = 0.0
        for parameter in self.estimator.model.parameters():
            total += float(parameter.detach().abs().sum().item())
        return total

    def _augment(self, observation: Observation) -> tuple[np.ndarray, np.ndarray]:
        """Append frozen ``(u_hat, d_hat / T)`` or return the raw features."""
        items = np.asarray(observation.item_features, dtype=np.float32)
        candidate = np.asarray(observation.candidate_features, dtype=np.float32)
        if not self.with_utility:
            return items, candidate
        extra_items = np.zeros((items.shape[0], 2), dtype=np.float32)
        horizon = max(1, self.cfg.max_steps)
        for index, slot in enumerate(observation.slots):
            if not slot.occupied:
                continue
            u_hat, d_hat = self.estimator.predict(
                items[index], observation.pool, observation.summary
            )
            extra_items[index, 0] = np.float32(u_hat)
            extra_items[index, 1] = np.float32(d_hat / horizon)
        extra_candidate = np.zeros(2, dtype=np.float32)
        if observation.step_type == "fact":
            u_hat, d_hat = self.estimator.predict(
                candidate, observation.pool, observation.summary
            )
            extra_candidate[0] = np.float32(u_hat)
            extra_candidate[1] = np.float32(d_hat / horizon)
        return (
            np.concatenate([items, extra_items], axis=1),
            np.concatenate([candidate, extra_candidate], axis=0),
        )

    def _tensors(
        self, observation: Observation
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        items, candidate = self._augment(observation)
        occupied = np.asarray(
            [slot.occupied for slot in observation.slots], dtype=np.bool_
        )
        return (
            torch.from_numpy(items).unsqueeze(0),
            torch.from_numpy(candidate).unsqueeze(0),
            torch.from_numpy(np.asarray(observation.summary, dtype=np.float32)).unsqueeze(0),
            torch.from_numpy(occupied).unsqueeze(0),
        )

    def act(self, observation: Observation, deterministic: bool = False):
        """Sample a fact action, or return the greedy action when evaluating."""
        self.net.eval()
        items, candidate, summary, occupied = self._tensors(observation)
        with torch.no_grad():
            logits, value = self.net(items, candidate, summary, occupied)
        if not torch.isfinite(logits).all() or not torch.isfinite(value).all():
            raise FloatingPointError("PPO produced a non-finite logit or value")
        distribution = Categorical(logits=logits)
        if deterministic:
            action = int(torch.argmax(logits, dim=-1).item())
            logp = float(distribution.log_prob(torch.tensor([action])).item())
        else:
            draw = distribution.sample()
            action = int(draw.item())
            logp = float(distribution.log_prob(draw).item())
        if not 0 <= action <= self.cfg.memory_capacity:
            raise RuntimeError(f"action {action} is outside 0..{self.cfg.memory_capacity}")
        return action, logp, float(value.item()), float(distribution.entropy().item())

    def evaluate_batch(
        self,
        items: torch.Tensor,
        candidate: torch.Tensor,
        summary: torch.Tensor,
        occupied: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, values = self.net(items, candidate, summary, occupied)
        distribution = Categorical(logits=logits)
        logp = distribution.log_prob(actions)
        entropy = distribution.entropy()
        return logp, entropy, values

    def update(self, rollout: Rollout, seed: int | None = None) -> dict[str, float]:
        """One PPO update. The actor term is masked to fact steps."""
        self.net.train()
        fact = rollout.is_fact.astype(bool)
        if not fact.any():
            raise RuntimeError("a PPO batch contained no fact steps")
        advantages = rollout.advantages.astype(np.float32).copy()
        fact_adv = advantages[fact]
        advantages[fact] = (fact_adv - fact_adv.mean()) / (float(fact_adv.std()) + 1e-8)
        items = torch.from_numpy(rollout.items)
        candidate = torch.from_numpy(rollout.candidate)
        summary = torch.from_numpy(rollout.summary)
        occupied = torch.from_numpy(rollout.occupied.astype(np.bool_))
        actions = torch.from_numpy(rollout.actions.astype(np.int64))
        old_logp = torch.from_numpy(rollout.logp.astype(np.float32))
        adv = torch.from_numpy(advantages)
        returns = torch.from_numpy(rollout.returns.astype(np.float32))
        fact_mask = torch.from_numpy(fact)
        count = len(rollout.rewards)
        rng = np.random.default_rng(self.cfg.global_seed if seed is None else seed)
        last_actor = 0.0
        last_critic = 0.0
        last_entropy = 0.0
        for _ in range(self.cfg.ppo_epochs):
            order = rng.permutation(count)
            for start in range(0, count, self.cfg.ppo_minibatch):
                index = order[start : start + self.cfg.ppo_minibatch]
                batch_fact = fact_mask[index]
                logp, entropy, values = self.evaluate_batch(
                    items[index],
                    candidate[index],
                    summary[index],
                    occupied[index],
                    actions[index],
                )
                if not torch.isfinite(logp).all() or not torch.isfinite(values).all():
                    raise FloatingPointError("non-finite PPO log-probability or value")
                loss, actor, critic = ppo_objective(
                    logp,
                    old_logp[index],
                    adv[index],
                    entropy,
                    values,
                    returns[index],
                    batch_fact,
                    self.cfg.clip_eps,
                    self.cfg.entropy_coef,
                    self.cfg.value_coef,
                )
                entropy_term = entropy[batch_fact].mean() if bool(batch_fact.any()) else logp.sum() * 0.0
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.grad_clip)
                self.optimizer.step()
                last_actor = float(actor.detach())
                last_critic = float(critic.detach())
                last_entropy = float(entropy_term.detach())
        self.net.eval()
        return {
            "actor_loss": last_actor,
            "value_loss": last_critic,
            "entropy": last_entropy,
        }

    def save(self, path: str | Path, train_seeds: list[int]) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "with_utility": self.with_utility,
                "item_dim": self.item_dim,
                "train_seeds": list(train_seeds),
                "config": self.cfg.to_dict(),
            },
            destination,
        )

    @classmethod
    def load(cls, path: str | Path, cfg: RunConfig, estimator=None) -> "PPOAgent":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        agent = cls(cfg, with_utility=bool(payload["with_utility"]), estimator=estimator)
        if int(payload["item_dim"]) != agent.item_dim:
            raise ValueError(
                f"checkpoint item dim {payload['item_dim']} != {agent.item_dim}"
            )
        agent.net.load_state_dict(payload["state_dict"])
        if "optimizer" in payload:
            agent.optimizer.load_state_dict(payload["optimizer"])
        agent.net.eval()
        agent.train_seeds = list(payload.get("train_seeds", []))
        return agent


def collect_episode(env, agent: PPOAgent, seed: int, suite: str) -> tuple[dict, dict]:
    """Run one episode through ``MemoryEnv`` and keep every event."""
    observation = env.reset(seed, suite)
    rows: list[dict] = []
    hits = 0
    queries = 0
    done = False
    while not done:
        if observation.step_type not in ("fact", "query"):
            break
        is_fact = observation.step_type == "fact"
        items, candidate = agent._augment(observation)
        occupied = np.asarray([slot.occupied for slot in observation.slots], dtype=np.bool_)
        event = env.episode.events[env.pos]
        if is_fact:
            action, logp, value, entropy = agent.act(observation, deterministic=False)
            record_id = int(event.record_id) if isinstance(event, FactEvent) else -1
        else:
            action, logp, value, entropy = 0, 0.0, _value_only(agent, observation), 0.0
            record_id = -1
        _next, reward, done, info = env.step(action if is_fact else None)
        if info["step_type"] == "query":
            queries += 1
            hits += int(reward)
        rows.append(
            {
                "items": items,
                "candidate": candidate,
                "summary": np.asarray(observation.summary, dtype=np.float32),
                "occupied": occupied,
                "action": int(action),
                "logp": float(logp),
                "reward": float(reward),
                "value": float(value),
                "is_fact": is_fact,
                "record_id": record_id,
                "t": int(observation.t),
                "entropy": float(entropy),
            }
        )
        observation = _next
    rewards = np.asarray([row["reward"] for row in rows], dtype=np.float32)
    values = np.asarray([row["value"] for row in rows], dtype=np.float32)
    advantages, returns = compute_gae(rewards, values, agent.cfg.gamma, agent.cfg.gae_lambda)
    episode = {
        "rows": rows,
        "advantages": advantages,
        "returns": returns,
        "records": list(env.episode.records),
        "events": list(env.episode.events),
    }
    stats = {
        "seed": seed,
        "suite": suite,
        "success": (hits / queries) if queries else 0.0,
        "n_queries": queries,
        "n_hits": hits,
        "n_facts": int(sum(row["is_fact"] for row in rows)),
    }
    return episode, stats


def _value_only(agent: PPOAgent, observation: Observation) -> float:
    agent.net.eval()
    items, candidate, summary, occupied = agent._tensors(observation)
    with torch.no_grad():
        _logits, value = agent.net(items, candidate, summary, occupied)
    if not torch.isfinite(value).all():
        raise FloatingPointError("PPO critic produced a non-finite value")
    return float(value.item())


def stack_episodes(episodes: list[dict]) -> Rollout:
    rows = [row for episode in episodes for row in episode["rows"]]
    advantages = np.concatenate([episode["advantages"] for episode in episodes])
    returns = np.concatenate([episode["returns"] for episode in episodes])
    return Rollout(
        items=np.stack([row["items"] for row in rows]).astype(np.float32),
        candidate=np.stack([row["candidate"] for row in rows]).astype(np.float32),
        summary=np.stack([row["summary"] for row in rows]).astype(np.float32),
        occupied=np.stack([row["occupied"] for row in rows]),
        actions=np.asarray([row["action"] for row in rows], dtype=np.int64),
        logp=np.asarray([row["logp"] for row in rows], dtype=np.float32),
        rewards=np.asarray([row["reward"] for row in rows], dtype=np.float32),
        values=np.asarray([row["value"] for row in rows], dtype=np.float32),
        is_fact=np.asarray([row["is_fact"] for row in rows], dtype=np.bool_),
        advantages=advantages.astype(np.float32),
        returns=returns.astype(np.float32),
        record_ids=np.asarray([row["record_id"] for row in rows], dtype=np.int64),
        times=np.asarray([row["t"] for row in rows], dtype=np.int64),
        entropy=np.asarray([row["entropy"] for row in rows], dtype=np.float32),
    )


def delay_bins(episodes: list[dict]) -> dict[str, float]:
    """Mean absolute advantage by delay from a write to the next gold query.

    This reads the episode catalog after the fact. It is a log, not a feature.
    """
    groups = {"0-10": [], "10-30": [], "30-60": [], "60+": [], "never": []}
    for episode in episodes:
        for row, advantage in zip(episode["rows"], episode["advantages"]):
            if not row["is_fact"] or row["action"] == 0:
                continue
            delay = None
            for event in episode["events"]:
                if not isinstance(event, QueryEvent) or event.t <= row["t"]:
                    continue
                if row["record_id"] in answers(event.query, episode["records"]):
                    delay = event.t - row["t"]
                    break
            magnitude = abs(float(advantage))
            if delay is None:
                groups["never"].append(magnitude)
            elif delay <= 10:
                groups["0-10"].append(magnitude)
            elif delay <= 30:
                groups["10-30"].append(magnitude)
            elif delay <= 60:
                groups["30-60"].append(magnitude)
            else:
                groups["60+"].append(magnitude)
    return {
        name: (float(np.mean(values)) if values else 0.0) for name, values in groups.items()
    }


def rollout_report(rollout: Rollout, episode_stats: list[dict]) -> dict[str, float]:
    fact = rollout.is_fact.astype(bool)
    actions = rollout.actions[fact]
    capacity = int(rollout.occupied.shape[1])
    counts = np.bincount(actions, minlength=capacity + 1).astype(np.float64)
    shares = counts / max(1, counts.sum())
    query = ~fact
    success_values = [row["success"] for row in episode_stats]
    report = {
        "train_success": float(np.mean(success_values)) if success_values else 0.0,
        "n_fact": int(fact.sum()),
        "n_query": int(query.sum()),
        "reward_sum": float(rollout.rewards.sum()),
        "fact_reward_sum": float(rollout.rewards[fact].sum()) if fact.any() else 0.0,
        "query_reward_sum": float(rollout.rewards[query].sum()) if query.any() else 0.0,
        "explained_variance": explained_variance(rollout.returns, rollout.values),
        "mean_abs_value_fact": float(np.mean(np.abs(rollout.values[fact]))) if fact.any() else 0.0,
        "mean_abs_value_query": float(np.mean(np.abs(rollout.values[query]))) if query.any() else 0.0,
        "max_action_share": float(shares.max()) if len(shares) else 0.0,
        "entropy_proxy": float(-(shares[shares > 0] * np.log(shares[shares > 0])).sum()),
        "mean_entropy": float(np.mean(rollout.entropy[fact])) if fact.any() else 0.0,
    }
    for index, share in enumerate(shares):
        report[f"action_{index}"] = float(share)
    return report
