"""Tabular Q-learning agent for the MemRL environment.

How Delayed Rewards Propagate to Storage Decisions
===================================================
STORE / IGNORE / REPLACE actions receive **zero immediate reward**.  Their value
is learned through the Bellman equation:

    Q(s, a) ← Q(s, a) + α [ r + γ max_a' Q(s', a') − Q(s, a) ]

When a query step later yields +10 (hit) or −8 (miss), that reward is
reflected in Q(s_query, a_retrieve).  On the *next* Q-update for the
preceding fact step, the term  γ max_a' Q(s', a')  carries the value of
having the right fact in memory back to the STORE decision.  Over many
episodes, STORE in states where the fact is likely to be queried
acquires positive expected value, while STORE in low-value states does
not — all without any artificial immediate bonus.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np

from memrl.environment.info_stream_env import NUM_ACTIONS, Action, StepType
from memrl.utils.config import AgentConfig

logger = logging.getLogger("memrl.agents.q_learning")


class StateDiscretiser:
    """Discretise continuous observations into a compact, partitioned state index.

    Separates FACT states (governed by fact importance, topic frequency,
    query similarity, utilisation, weakest age/usage) from QUERY states
    (governed by retrieval relevance, relevance gap, topic frequency, utilisation).
    Avoids cartesian product inflation across inactive mode dimensions.
    """

    def __init__(self, config: AgentConfig):
        self.config = config

        # Fact bins: [importance, frequency, similarity, utilisation, age, usage]
        self.fact_bins = [
            config.importance_bins,
            config.frequency_bins,
            config.similarity_bins,
            config.utilisation_bins,
            config.age_bins,
            config.age_bins,
        ]
        self.num_fact_states = 1
        for b in self.fact_bins:
            self.num_fact_states *= b

        # Query bins: [best_relevance, relevance_gap, frequency, utilisation]
        self.query_bins = [
            config.relevance_bins,
            config.relevance_bins,
            config.frequency_bins,
            config.utilisation_bins,
        ]
        self.num_query_states = 1
        for b in self.query_bins:
            self.num_query_states *= b

        self.num_states = self.num_fact_states + self.num_query_states

    def discretise(self, obs: np.ndarray) -> int:
        """Map observation vector to an integer state index."""
        step_type = int(obs[0] + 0.5)

        if step_type == 0:  # FACT step
            vals = [obs[1], obs[2], obs[3], obs[4], obs[5], obs[6]]
            state = 0
            multiplier = 1
            for i in reversed(range(len(self.fact_bins))):
                b = self.fact_bins[i]
                v = float(vals[i])
                bin_idx = max(0, min(b - 1, int(v * (b - 1) + 0.5)))
                state += bin_idx * multiplier
                multiplier *= b
            return state

        else:  # QUERY step
            vals = [obs[7], obs[8], obs[2], obs[4]]
            state = 0
            multiplier = 1
            for i in reversed(range(len(self.query_bins))):
                b = self.query_bins[i]
                v = float(vals[i])
                bin_idx = max(0, min(b - 1, int(v * (b - 1) + 0.5)))
                state += bin_idx * multiplier
                multiplier *= b
            return self.num_fact_states + state


class QLearningAgent:
    """Tabular Q-learning agent for the InfoStreamEnv.

    Supports:
    - ε-greedy exploration with decay
    - Action masking
    - Training and evaluation modes
    - Policy saving and loading
    - Training progress logging
    """

    def __init__(self, config: Optional[AgentConfig] = None):
        self.config = config or AgentConfig()
        self.discretiser = StateDiscretiser(self.config)

        # Q-table: shape (num_states, num_actions)
        self.q_table = np.zeros(
            (self.discretiser.num_states, NUM_ACTIONS), dtype=np.float64
        )

        # Exploration
        self.epsilon = self.config.epsilon_start

        # Training state
        self.training = True
        self.total_steps = 0
        self.episodes_trained = 0

        # Logging
        self._episode_rewards: list[float] = []
        self._episode_lengths: list[int] = []
        self._q_updates: list[float] = []

        logger.info(
            "Q-learning agent initialised: %d states × %d actions = %d entries",
            self.discretiser.num_states,
            NUM_ACTIONS,
            self.q_table.size,
        )

    # ── Action selection ────────────────────────────────────────────

    def select_action(
        self, obs: dict[str, np.ndarray], greedy: bool = False
    ) -> int:
        """Select an action using ε-greedy policy with action masking.

        Args:
            obs: Observation dict with 'obs' and 'action_mask'.
            greedy: If True, always pick the best action (evaluation mode).

        Returns:
            Integer action.
        """
        state = self.discretiser.discretise(obs["obs"])
        mask = obs["action_mask"]

        valid_actions = [a for a in range(NUM_ACTIONS) if mask[a] == 1]
        if not valid_actions:
            # Fallback: should not happen with correct masks
            return 0

        if not greedy and self.training and np.random.random() < self.epsilon:
            # Explore: random valid action
            return int(np.random.choice(valid_actions))

        # Exploit: best Q-value among valid actions
        q_values = self.q_table[state].copy()
        # Mask invalid actions with -inf
        for a in range(NUM_ACTIONS):
            if mask[a] == 0:
                q_values[a] = -np.inf

        best_action = int(np.argmax(q_values))
        if mask[best_action] == 0:
            # Safety fallback
            best_action = valid_actions[0]

        return best_action

    # ── Learning ────────────────────────────────────────────────────

    def update(
        self,
        obs: dict[str, np.ndarray],
        action: int,
        reward: float,
        next_obs: dict[str, np.ndarray],
        done: bool,
    ) -> float:
        """Perform a Q-learning update.

        Q(s,a) ← Q(s,a) + α [ r + γ max_a' Q(s',a') − Q(s,a) ]

        Args:
            obs: Current observation.
            action: Action taken.
            reward: Reward received.
            next_obs: Next observation.
            done: Whether the episode ended.

        Returns:
            TD error magnitude.
        """
        state = self.discretiser.discretise(obs["obs"])
        next_state = self.discretiser.discretise(next_obs["obs"])
        next_mask = next_obs["action_mask"]

        # Compute target
        if done:
            target = reward
        else:
            # Max Q over valid next actions
            next_q = self.q_table[next_state].copy()
            for a in range(NUM_ACTIONS):
                if next_mask[a] == 0:
                    next_q[a] = -np.inf
            max_next_q = np.max(next_q)
            if max_next_q == -np.inf:
                max_next_q = 0.0
            target = reward + self.config.discount_factor * max_next_q

        # TD update
        old_q = self.q_table[state, action]
        td_error = target - old_q
        self.q_table[state, action] += self.config.learning_rate * td_error

        self.total_steps += 1
        self._q_updates.append(abs(td_error))

        return abs(td_error)

    def decay_epsilon(self) -> None:
        """Decay exploration rate after an episode."""
        self.epsilon = max(
            self.config.epsilon_end,
            self.epsilon * self.config.epsilon_decay,
        )
        self.episodes_trained += 1

    # ── Training / evaluation mode ──────────────────────────────────

    def train_mode(self) -> None:
        self.training = True

    def eval_mode(self) -> None:
        self.training = False

    # ── Policy persistence ──────────────────────────────────────────

    def save(self, path: Optional[str] = None) -> str:
        """Save Q-table and metadata to disk."""
        path = path or self.config.policy_path
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)

        np.savez(
            p,
            q_table=self.q_table,
            epsilon=np.array([self.epsilon]),
            episodes_trained=np.array([self.episodes_trained]),
            total_steps=np.array([self.total_steps]),
        )
        logger.info("Policy saved to %s", path)
        return str(p)

    def load(self, path: Optional[str] = None) -> None:
        """Load Q-table and metadata from disk."""
        path = path or self.config.policy_path
        data = np.load(path)
        self.q_table = data["q_table"]
        self.epsilon = float(data["epsilon"][0])
        self.episodes_trained = int(data["episodes_trained"][0])
        self.total_steps = int(data["total_steps"][0])
        logger.info(
            "Policy loaded from %s (episodes=%d, epsilon=%.4f)",
            path,
            self.episodes_trained,
            self.epsilon,
        )

    # ── Statistics ──────────────────────────────────────────────────

    def log_episode(self, reward: float, length: int) -> None:
        """Record episode statistics."""
        self._episode_rewards.append(reward)
        self._episode_lengths.append(length)

    @property
    def training_stats(self) -> dict[str, Any]:
        """Return training statistics."""
        stats: dict[str, Any] = {
            "episodes_trained": self.episodes_trained,
            "total_steps": self.total_steps,
            "epsilon": self.epsilon,
            "q_table_nonzero": int(np.count_nonzero(self.q_table)),
            "q_table_size": self.q_table.size,
        }
        if self._episode_rewards:
            recent = self._episode_rewards[-100:]
            stats["mean_reward_100"] = float(np.mean(recent))
            stats["std_reward_100"] = float(np.std(recent))
            stats["max_reward"] = float(np.max(self._episode_rewards))
            stats["min_reward"] = float(np.min(self._episode_rewards))
        if self._q_updates:
            recent_td = self._q_updates[-1000:]
            stats["mean_td_error"] = float(np.mean(recent_td))
        return stats

    @property
    def episode_rewards(self) -> list[float]:
        return list(self._episode_rewards)

    def decide_storage(self, text: str, topic: str, importance: float,
                       memory_store: Any) -> str:
        """Decision interface for MemoryManager integration.

        Constructs a synthetic observation from the current state and picks
        an action using the learned policy.
        """
        # Build approximate observation
        obs = np.zeros(9, dtype=np.float32)
        obs[0] = 0.0  # FACT step
        obs[1] = importance
        obs[2] = 0.3  # Approximate topic frequency
        obs[3] = 0.3  # Approximate query similarity
        obs[4] = memory_store.count() / max(1, memory_store.capacity)

        # Build mask
        mask = np.zeros(NUM_ACTIONS, dtype=np.int8)
        mask[Action.IGNORE] = 1
        if not memory_store.is_full():
            mask[Action.STORE] = 1
        if memory_store.count() > 0:
            mask[Action.REPLACE] = 1

        obs_dict = {"obs": obs, "action_mask": mask}
        action = self.select_action(obs_dict, greedy=not self.training)

        return {Action.IGNORE: "ignore", Action.STORE: "store",
                Action.REPLACE: "replace"}.get(Action(action), "ignore")

    def decide_retrieval(self, query: str, memory_store: Any) -> int:
        """Decision interface for MemoryManager retrieval."""
        obs = np.zeros(9, dtype=np.float32)
        obs[0] = 1.0  # QUERY step
        obs[4] = memory_store.count() / max(1, memory_store.capacity)

        if memory_store.count() > 0:
            results = memory_store.search_by_text(query, top_k=2)
            if results:
                q_words = set(query.lower().split())
                w1 = len(q_words & set(results[0].text.lower().split())) / max(1, len(q_words))
                obs[7] = min(1.0, w1 + 0.3)
                if len(results) > 1:
                    w2 = len(q_words & set(results[1].text.lower().split())) / max(1, len(q_words))
                    obs[8] = max(0.0, obs[7] - min(1.0, w2 + 0.3))
                else:
                    obs[8] = obs[7]

        mask = np.zeros(NUM_ACTIONS, dtype=np.int8)
        mask[Action.RETRIEVE_0] = 1
        if memory_store.count() > 0:
            mask[Action.RETRIEVE_1] = 1
            mask[Action.RETRIEVE_3] = 1

        obs_dict = {"obs": obs, "action_mask": mask}
        action = self.select_action(obs_dict, greedy=not self.training)

        return {Action.RETRIEVE_0: 0, Action.RETRIEVE_1: 1,
                Action.RETRIEVE_3: 3}.get(Action(action), 1)
