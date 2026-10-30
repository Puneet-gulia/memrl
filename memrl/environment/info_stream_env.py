"""Custom Gymnasium environment for the MemRL information-stream task.

MDP Formulation
===============
- **State**: Discretised observation of (step_type, noisy_importance, topic_frequency,
  similarity_to_recent_queries, memory_utilisation, weakest_memory_age,
  weakest_memory_usage, best_relevance, relevance_gap).
- **Actions**:
  - On a FACT step: IGNORE (0), STORE (1), REPLACE_weakest (2).
  - On a QUERY step: RETRIEVE_0 (3), RETRIEVE_1 (4), RETRIEVE_3 (5).
- **Transition**: The environment moves to the next item in the synthetic stream.
- **Reward**: Outcome-based. STORE/IGNORE have zero immediate reward; their value
  propagates through discounted future returns when a query later uses (or misses)
  the stored fact.  Query steps receive +success / −failure rewards.
- **Termination**: After ``max_steps`` steps.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from memrl.environment.synthetic_stream import Fact, Query, SyntheticStreamGenerator
from memrl.utils.config import EnvironmentConfig, RewardConfig


# ──────────────────────────────────────────────────────────────────────
# Actions
# ──────────────────────────────────────────────────────────────────────

class StepType(IntEnum):
    FACT = 0
    QUERY = 1


class Action(IntEnum):
    # Fact actions
    IGNORE = 0
    STORE = 1
    REPLACE = 2  # Replace weakest memory

    # Query actions
    RETRIEVE_0 = 3
    RETRIEVE_1 = 4
    RETRIEVE_3 = 5


FACT_ACTIONS = {Action.IGNORE, Action.STORE, Action.REPLACE}
QUERY_ACTIONS = {Action.RETRIEVE_0, Action.RETRIEVE_1, Action.RETRIEVE_3}
NUM_ACTIONS = 6


# ──────────────────────────────────────────────────────────────────────
# Observation layout
# ──────────────────────────────────────────────────────────────────────

# Observation is a flat vector:
# [step_type (0/1),
#  noisy_importance,
#  topic_frequency,
#  similarity_to_recent_queries,
#  memory_utilisation,
#  weakest_age (normalised),
#  weakest_usage (normalised),
#  best_relevance,
#  relevance_gap,
#  action_mask (6 binary)]

OBS_DIM = 9  # Continuous features (before action mask)
MASK_DIM = NUM_ACTIONS


# ──────────────────────────────────────────────────────────────────────
# Environment
# ──────────────────────────────────────────────────────────────────────

class InfoStreamEnv(gym.Env):
    """Gymnasium environment simulating an information stream with memory management.

    The agent decides what to store, ignore, replace, and how much to retrieve,
    subject to a fixed memory capacity.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        env_config: Optional[EnvironmentConfig] = None,
        reward_config: Optional[RewardConfig] = None,
        eviction_policy: str = "weakest",
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self.env_config = env_config or EnvironmentConfig()
        self.reward_config = reward_config or RewardConfig()
        self.eviction_policy = eviction_policy
        self._oracle_eviction_fn = None
        self.render_mode = render_mode

        # Spaces
        self.observation_space = spaces.Dict(
            {
                "obs": spaces.Box(
                    low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
                ),
                "action_mask": spaces.MultiBinary(NUM_ACTIONS),
            }
        )
        self.action_space = spaces.Discrete(NUM_ACTIONS)

        # Stream generator
        self._generator = SyntheticStreamGenerator(
            num_topics=self.env_config.num_topics,
            noise_level=self.env_config.noise_level,
            supersede_prob=self.env_config.supersede_prob,
            irrelevant_prob=self.env_config.irrelevant_prob,
            topic_skew=self.env_config.topic_skew,
            query_recency_bias=self.env_config.query_recency_bias,
            seed=self.env_config.seed,
        )

        # Internal state
        self._memory: list[dict[str, Any]] = []  # The memory store
        self._capacity = self.env_config.memory_capacity
        self._step_count = 0
        self._current_item: Optional[Fact | Query] = None
        self._current_step_type: StepType = StepType.FACT
        self._recent_queries: list[Query] = []
        self._recent_query_window = 10
        self._episode_reward = 0.0

        # Retrieval cache for current query step
        self._ranked_memories: list[dict[str, Any]] = []

        # Logging
        self._decision_log: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ reset
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._generator = SyntheticStreamGenerator(
                num_topics=self.env_config.num_topics,
                noise_level=self.env_config.noise_level,
                supersede_prob=self.env_config.supersede_prob,
                irrelevant_prob=self.env_config.irrelevant_prob,
                topic_skew=self.env_config.topic_skew,
                query_recency_bias=self.env_config.query_recency_bias,
                seed=seed,
            )
        else:
            self._generator.reset()

        self._memory = []
        self._step_count = 0
        self._recent_queries = []
        self._episode_reward = 0.0
        self._decision_log = []
        self._ranked_memories = []

        # Generate the first item
        self._advance_stream()
        obs = self._get_observation()
        info = self._get_info()
        return obs, info

    # ------------------------------------------------------------------- step
    def step(
        self, action: int
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        """Execute one step.

        Args:
            action: Integer action (0-5).

        Returns:
            (observation, reward, terminated, truncated, info)
        """
        action = Action(action)
        reward = 0.0

        # Validate action against mask
        mask = self._compute_action_mask()
        if mask[action] == 0:
            # Invalid action: apply small penalty and treat as no-op
            reward = -1.0
            # Clamp to a valid action
            if self._current_step_type == StepType.FACT:
                action = Action.IGNORE
            else:
                action = Action.RETRIEVE_0

        # ── Execute action ──
        if self._current_step_type == StepType.FACT:
            reward += self._handle_fact_action(action)
        else:
            reward += self._handle_query_action(action)

        # Storage cost: per occupied slot per step
        reward += self.reward_config.storage_cost * len(self._memory)

        self._episode_reward += reward
        self._step_count += 1

        # ── Advance ──
        terminated = self._step_count >= self.env_config.max_steps
        truncated = False

        if not terminated:
            self._advance_stream()

        obs = self._get_observation()
        info = self._get_info()
        info["step_reward"] = reward

        return obs, reward, terminated, truncated, info

    # ──────────────────────────────────────────────────────────────────
    # Fact handling
    # ──────────────────────────────────────────────────────────────────

    def _handle_fact_action(self, action: Action) -> float:
        """Handle IGNORE / STORE / REPLACE for a fact step.

        Returns reward (always 0 for fact steps — no artificial bonuses).
        """
        assert isinstance(self._current_item, Fact)
        fact = self._current_item

        log_entry = {
            "step": self._step_count,
            "type": "fact",
            "fact_id": fact.fact_id,
            "text": fact.text,
            "topic": fact.topic,
            "importance": fact.importance,
            "noisy_importance": fact.noisy_importance,
            "action": action.name,
            "is_irrelevant": fact.is_irrelevant,
        }

        if action == Action.IGNORE:
            pass  # Do nothing

        elif action == Action.STORE:
            if len(self._memory) < self._capacity:
                self._memory.append(self._fact_to_memory(fact))
            # If full, treat as IGNORE (mask should prevent this)

        elif action == Action.REPLACE:
            if len(self._memory) > 0:
                evict_idx = self._find_eviction_index()
                log_entry["replaced_id"] = self._memory[evict_idx]["fact_id"]
                self._memory[evict_idx] = self._fact_to_memory(fact)

        self._decision_log.append(log_entry)
        return 0.0  # No immediate reward for storage decisions

    def _find_eviction_index(self) -> int:
        """Find the index of the memory to evict based on the active eviction_policy."""
        if not self._memory:
            return 0
        if self.eviction_policy == "fifo":
            return int(np.argmin([m["timestamp"] for m in self._memory]))
        elif self.eviction_policy == "lru":
            return int(np.argmin([m.get("last_accessed", m["timestamp"]) for m in self._memory]))
        elif self.eviction_policy == "lfu":
            return int(min(range(len(self._memory)), key=lambda i: (self._memory[i]["usage_count"], self._memory[i]["timestamp"])))
        elif self.eviction_policy == "oracle" and self._oracle_eviction_fn is not None:
            return int(self._oracle_eviction_fn(self))
        else:  # "weakest" (composite heuristic for RL agent)
            return self._find_weakest_memory()

    def _fact_to_memory(self, fact: Fact) -> dict[str, Any]:
        """Convert a Fact to a memory entry."""
        return {
            "fact_id": fact.fact_id,
            "text": fact.text,
            "topic": fact.topic,
            "importance": fact.importance,
            "noisy_importance": fact.noisy_importance,
            "timestamp": fact.timestamp,
            "last_accessed": fact.timestamp,
            "usage_count": 0,
            "supersedes": fact.supersedes,
            "is_irrelevant": fact.is_irrelevant,
        }

    def _find_weakest_memory(self) -> int:
        """Find the index of the 'weakest' memory for replacement.

        Weakness = low importance × low usage × high age.
        """
        if not self._memory:
            return 0

        scores = []
        for mem in self._memory:
            age = self._step_count - mem["timestamp"] + 1
            # Lower score = weaker memory = better replacement candidate
            score = (
                mem["noisy_importance"] * 0.4
                + (mem["usage_count"] / max(1, self._step_count)) * 0.3
                + (1.0 / age) * 0.3  # Recency bonus
            )
            scores.append(score)

        return int(np.argmin(scores))

    # ──────────────────────────────────────────────────────────────────
    # Query handling
    # ──────────────────────────────────────────────────────────────────

    def _handle_query_action(self, action: Action) -> float:
        """Handle RETRIEVE_0 / RETRIEVE_1 / RETRIEVE_3 for a query step.

        Returns outcome-based reward.
        """
        assert isinstance(self._current_item, Query)
        query = self._current_item

        num_retrieve = {Action.RETRIEVE_0: 0, Action.RETRIEVE_1: 1, Action.RETRIEVE_3: 3}
        k = num_retrieve.get(action, 0)

        # Rank memories by relevance
        self._ranked_memories = self._rank_memories_for_query(query)
        retrieved = self._ranked_memories[:k]

        # Update usage counts and recency
        for mem in retrieved:
            for m in self._memory:
                if m["fact_id"] == mem["fact_id"]:
                    m["usage_count"] += 1
                    m["last_accessed"] = self._step_count

        # Check if any retrieved memory contains a required fact
        retrieved_ids = {m["fact_id"] for m in retrieved}
        required_ids = set(query.required_fact_ids)
        stored_ids = {m["fact_id"] for m in self._memory}

        hit = bool(retrieved_ids & required_ids)
        fact_in_memory = bool(stored_ids & required_ids)

        # Reward
        reward = 0.0
        if hit:
            reward += self.reward_config.query_success
        else:
            reward += self.reward_config.query_failure

        # Retrieval cost
        reward += self.reward_config.retrieval_cost * k

        log_entry = {
            "step": self._step_count,
            "type": "query",
            "query_id": query.query_id,
            "text": query.text,
            "topic": query.topic,
            "required_fact_ids": query.required_fact_ids,
            "retrieved_ids": list(retrieved_ids),
            "hit": hit,
            "fact_in_memory": fact_in_memory,
            "num_retrieved": k,
            "action": action.name,
            "reward": reward,
        }
        self._decision_log.append(log_entry)

        # Track recent queries
        self._recent_queries.append(query)
        if len(self._recent_queries) > self._recent_query_window:
            self._recent_queries.pop(0)

        return reward

    def _rank_memories_for_query(self, query: Query) -> list[dict[str, Any]]:
        """Rank stored memories by relevance to the query.

        Uses topic matching and text overlap as a simple relevance proxy.
        """
        if not self._memory:
            return []

        scored = []
        for mem in self._memory:
            score = 0.0

            # Topic match is a strong signal
            if mem["topic"] == query.topic:
                score += 0.6

            # Word overlap
            query_words = set(query.text.lower().split())
            mem_words = set(mem["text"].lower().split())
            overlap = len(query_words & mem_words)
            score += 0.4 * min(1.0, overlap / max(1, len(query_words)))

            scored.append((score, mem))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [mem for _, mem in scored]

    # ──────────────────────────────────────────────────────────────────
    # Stream advancement
    # ──────────────────────────────────────────────────────────────────

    def _advance_stream(self) -> None:
        """Generate the next item (fact or query) from the stream."""
        if self._generator.rng.random() < self.env_config.fact_query_ratio:
            self._current_item = self._generator.generate_fact()
            self._current_step_type = StepType.FACT
        else:
            query = self._generator.generate_query()
            if query is not None:
                self._current_item = query
                self._current_step_type = StepType.QUERY
            else:
                # No valid query possible yet — generate a fact instead
                self._current_item = self._generator.generate_fact()
                self._current_step_type = StepType.FACT

    # ──────────────────────────────────────────────────────────────────
    # Observation
    # ──────────────────────────────────────────────────────────────────

    def _get_observation(self) -> dict[str, np.ndarray]:
        """Build the observation dict."""
        obs = np.zeros(OBS_DIM, dtype=np.float32)

        # 0: step_type
        obs[0] = float(self._current_step_type)

        if isinstance(self._current_item, Fact):
            fact = self._current_item
            # 1: noisy importance
            obs[1] = fact.noisy_importance
            # 2: topic frequency
            freqs = self._generator.get_topic_frequencies()
            obs[2] = freqs[fact.topic] if fact.topic >= 0 else 0.0
            # 3: similarity to recent queries (same topic)
            obs[3] = self._fact_query_similarity(fact)
        elif isinstance(self._current_item, Query):
            query = self._current_item
            obs[1] = 0.0  # N/A for queries
            freqs = self._generator.get_topic_frequencies()
            obs[2] = freqs[query.topic] if query.topic >= 0 else 0.0
            obs[3] = 0.0  # N/A

            # Best relevance and gap for retrieval decision
            ranked = self._rank_memories_for_query(query)
            self._ranked_memories = ranked
            if ranked:
                best_score = self._score_memory_query(ranked[0], query)
                obs[7] = best_score
                if len(ranked) > 1:
                    second_score = self._score_memory_query(ranked[1], query)
                    obs[8] = best_score - second_score
                else:
                    obs[8] = best_score

        # 4: memory utilisation
        obs[4] = len(self._memory) / max(1, self._capacity)

        # 5-6: weakest memory age and usage
        if self._memory:
            weakest_idx = self._find_weakest_memory()
            weakest = self._memory[weakest_idx]
            age = self._step_count - weakest["timestamp"] + 1
            obs[5] = min(1.0, age / max(1, self.env_config.max_steps))
            obs[6] = min(1.0, weakest["usage_count"] / max(1, self._step_count))
        else:
            obs[5] = 0.0
            obs[6] = 0.0

        # Clip to [0, 1]
        obs = np.clip(obs, 0.0, 1.0)

        mask = self._compute_action_mask()
        return {"obs": obs, "action_mask": np.array(mask, dtype=np.int8)}

    def _fact_query_similarity(self, fact: Fact) -> float:
        """How similar is this fact to recent queries? (topic overlap proxy)."""
        if not self._recent_queries:
            return 0.0
        same_topic = sum(1 for q in self._recent_queries if q.topic == fact.topic)
        return min(1.0, same_topic / max(1, len(self._recent_queries)))

    def _score_memory_query(self, mem: dict[str, Any], query: Query) -> float:
        """Score a memory's relevance to a query [0, 1]."""
        score = 0.0
        if mem["topic"] == query.topic:
            score += 0.6
        query_words = set(query.text.lower().split())
        mem_words = set(mem["text"].lower().split())
        overlap = len(query_words & mem_words)
        score += 0.4 * min(1.0, overlap / max(1, len(query_words)))
        return min(1.0, score)

    # ──────────────────────────────────────────────────────────────────
    # Action mask
    # ──────────────────────────────────────────────────────────────────

    def _compute_action_mask(self) -> list[int]:
        """Return a binary mask of valid actions.

        For FACT steps: IGNORE always valid; STORE valid if not full;
                        REPLACE valid if memory non-empty.
        For QUERY steps: RETRIEVE_0 always valid; RETRIEVE_1/3 valid if memories exist.
        """
        mask = [0] * NUM_ACTIONS

        if self._current_step_type == StepType.FACT:
            mask[Action.IGNORE] = 1
            if len(self._memory) < self._capacity:
                mask[Action.STORE] = 1
            if len(self._memory) > 0:
                mask[Action.REPLACE] = 1
        else:
            mask[Action.RETRIEVE_0] = 1
            if len(self._memory) > 0:
                mask[Action.RETRIEVE_1] = 1
            if len(self._memory) >= 3:
                mask[Action.RETRIEVE_3] = 1
            elif len(self._memory) > 0:
                # Allow RETRIEVE_3 even with < 3, will just return what's available
                mask[Action.RETRIEVE_3] = 1

        return mask

    # ──────────────────────────────────────────────────────────────────
    # Info
    # ──────────────────────────────────────────────────────────────────

    def _get_info(self) -> dict[str, Any]:
        """Build the info dict."""
        info: dict[str, Any] = {
            "step": self._step_count,
            "step_type": self._current_step_type.name,
            "memory_count": len(self._memory),
            "memory_capacity": self._capacity,
            "episode_reward": self._episode_reward,
        }

        if isinstance(self._current_item, Fact):
            info["fact_id"] = self._current_item.fact_id
            info["fact_text"] = self._current_item.text
            info["fact_topic"] = self._current_item.topic
            info["fact_importance"] = self._current_item.importance
            info["fact_noisy_importance"] = self._current_item.noisy_importance
            info["fact_is_irrelevant"] = self._current_item.is_irrelevant
        elif isinstance(self._current_item, Query):
            info["query_id"] = self._current_item.query_id
            info["query_text"] = self._current_item.text
            info["query_topic"] = self._current_item.topic
            info["required_fact_ids"] = self._current_item.required_fact_ids

        return info

    @property
    def decision_log(self) -> list[dict[str, Any]]:
        """Return the decision log for the current episode."""
        return self._decision_log

    @property
    def memory_contents(self) -> list[dict[str, Any]]:
        """Return a copy of current memory contents."""
        return [m.copy() for m in self._memory]

    def render(self) -> None:
        """Render current state to console."""
        if self.render_mode != "human":
            return
        item = self._current_item
        print(f"\n--- Step {self._step_count} ---")
        print(f"Memory: {len(self._memory)}/{self._capacity}")
        if isinstance(item, Fact):
            print(f"FACT [{item.fact_id}]: {item.text}")
            print(f"  Topic={item.topic} Imp={item.noisy_importance:.2f}")
        elif isinstance(item, Query):
            print(f"QUERY [{item.query_id}]: {item.text}")
            print(f"  Needs fact_ids={item.required_fact_ids}")
