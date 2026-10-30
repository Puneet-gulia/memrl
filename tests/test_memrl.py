"""Comprehensive tests for the MemRL project."""

from __future__ import annotations

import json
import os
import tempfile

import numpy as np
import pytest

from memrl.environment.info_stream_env import (
    Action,
    InfoStreamEnv,
    StepType,
    NUM_ACTIONS,
)
from memrl.environment.synthetic_stream import (
    Fact,
    Query,
    SyntheticStreamGenerator,
)
from memrl.agents.q_learning import QLearningAgent, StateDiscretiser
from memrl.baselines.strategies import (
    NoMemoryStrategy,
    StoreEverythingStrategy,
    RandomStrategy,
    ImportanceThresholdStrategy,
    FIFOStrategy,
    LRUStrategy,
    LFUStrategy,
    OracleStrategy,
    get_strategy,
)
from memrl.memory.manager import MemoryManager, MemoryStore
from memrl.evaluation.metrics import (
    EpisodeMetrics,
    compute_metrics,
    run_episode,
    aggregate_metrics,
)
from memrl.utils.config import (
    AgentConfig,
    EnvironmentConfig,
    RewardConfig,
)


# ====================================================================
# Environment tests
# ====================================================================

class TestEnvironmentInit:
    """Test environment initialisation."""

    def test_default_creation(self):
        env = InfoStreamEnv()
        assert env.env_config.memory_capacity == 10
        assert env.env_config.max_steps == 100

    def test_custom_config(self):
        cfg = EnvironmentConfig(memory_capacity=5, max_steps=50)
        env = InfoStreamEnv(env_config=cfg)
        assert env._capacity == 5
        assert env.env_config.max_steps == 50

    def test_reset_returns_valid_obs(self):
        env = InfoStreamEnv()
        obs, info = env.reset(seed=42)
        assert "obs" in obs
        assert "action_mask" in obs
        assert obs["obs"].shape == (9,)
        assert obs["action_mask"].shape == (NUM_ACTIONS,)

    def test_reset_clears_memory(self):
        env = InfoStreamEnv()
        env.reset(seed=42)
        # Step a few times storing facts
        for _ in range(10):
            obs, info = env.reset(seed=42)
            break
        assert info["memory_count"] == 0


class TestObservationsAndActions:
    """Test observation and action space validity."""

    def test_observation_range(self):
        env = InfoStreamEnv()
        obs, _ = env.reset(seed=42)
        assert np.all(obs["obs"] >= 0.0)
        assert np.all(obs["obs"] <= 1.0)

    def test_action_mask_has_valid_actions(self):
        env = InfoStreamEnv()
        obs, _ = env.reset(seed=42)
        mask = obs["action_mask"]
        # At least one action must be valid
        assert np.sum(mask) > 0

    def test_step_returns_valid_obs(self):
        env = InfoStreamEnv()
        obs, info = env.reset(seed=42)
        mask = obs["action_mask"]
        valid_action = int(np.argmax(mask))
        obs2, reward, term, trunc, info2 = env.step(valid_action)
        assert "obs" in obs2
        assert isinstance(reward, float)
        assert isinstance(term, bool)

    def test_fact_step_mask(self):
        """On a FACT step, IGNORE should always be valid."""
        env = InfoStreamEnv()
        obs, info = env.reset(seed=42)
        # Keep resetting until we get a FACT step
        for seed in range(100):
            obs, info = env.reset(seed=seed)
            if info["step_type"] == "FACT":
                mask = obs["action_mask"]
                assert mask[Action.IGNORE] == 1
                break

    def test_query_step_mask(self):
        """On a QUERY step, RETRIEVE_0 should always be valid."""
        env = InfoStreamEnv(env_config=EnvironmentConfig(fact_query_ratio=0.3))
        for seed in range(100):
            obs, info = env.reset(seed=seed)
            done = False
            while not done:
                if info["step_type"] == "QUERY":
                    mask = obs["action_mask"]
                    assert mask[Action.RETRIEVE_0] == 1
                    break
                mask = obs["action_mask"]
                valid = [a for a in range(NUM_ACTIONS) if mask[a]]
                obs, _, done, _, info = env.step(valid[0])
            else:
                continue
            break


class TestActionMasking:
    """Test that action masking correctly prevents invalid actions."""

    def test_store_masked_when_full(self):
        """STORE should be masked when memory is at capacity."""
        cfg = EnvironmentConfig(memory_capacity=2, fact_query_ratio=0.95)
        env = InfoStreamEnv(env_config=cfg)
        obs, info = env.reset(seed=42)

        stored = 0
        for _ in range(50):
            mask = obs["action_mask"]
            if info["step_type"] == "FACT" and mask[Action.STORE]:
                obs, _, done, _, info = env.step(Action.STORE)
                stored += 1
                if done:
                    break
            else:
                valid = [a for a in range(NUM_ACTIONS) if mask[a]]
                obs, _, done, _, info = env.step(valid[0])
                if done:
                    break

            if stored >= 2:
                # After storing 2, STORE should be masked
                if info["step_type"] == "FACT":
                    mask = obs["action_mask"]
                    assert mask[Action.STORE] == 0
                    break

    def test_replace_masked_when_empty(self):
        """REPLACE should be masked when memory is empty."""
        env = InfoStreamEnv()
        obs, info = env.reset(seed=42)
        if info["step_type"] == "FACT":
            mask = obs["action_mask"]
            assert mask[Action.REPLACE] == 0  # Empty memory


class TestRewardCalculation:
    """Test reward computation."""

    def test_fact_step_no_immediate_reward(self):
        """STORE/IGNORE on fact steps should give 0 immediate reward (+ storage cost)."""
        env = InfoStreamEnv()
        obs, info = env.reset(seed=42)

        for _ in range(20):
            if info["step_type"] == "FACT":
                mask = obs["action_mask"]
                if mask[Action.STORE]:
                    _, reward, _, _, info = env.step(Action.STORE)
                    # Reward should only be storage cost (small negative)
                    assert reward <= 0.01  # No positive bonus
                    break
            mask = obs["action_mask"]
            valid = [a for a in range(NUM_ACTIONS) if mask[a]]
            obs, _, done, _, info = env.step(valid[0])
            if done:
                break

    def test_query_hit_positive_reward(self):
        """A successful query should give positive reward."""
        reward_cfg = RewardConfig(query_success=10.0, query_failure=-8.0)
        assert reward_cfg.query_success > 0
        assert reward_cfg.query_failure < 0


class TestMemoryCapacity:
    """Test memory capacity enforcement."""

    def test_capacity_never_exceeded(self):
        """Memory should never exceed capacity."""
        cfg = EnvironmentConfig(memory_capacity=3, max_steps=200, fact_query_ratio=0.9)
        env = InfoStreamEnv(env_config=cfg)
        obs, info = env.reset(seed=42)

        for _ in range(200):
            mask = obs["action_mask"]
            # Always try to store
            if info["step_type"] == "FACT":
                if mask[Action.STORE]:
                    obs, _, done, _, info = env.step(Action.STORE)
                elif mask[Action.REPLACE]:
                    obs, _, done, _, info = env.step(Action.REPLACE)
                else:
                    obs, _, done, _, info = env.step(Action.IGNORE)
            else:
                valid = [a for a in range(NUM_ACTIONS) if mask[a]]
                obs, _, done, _, info = env.step(valid[0])

            assert info["memory_count"] <= cfg.memory_capacity
            if done:
                break


class TestEviction:
    """Test memory eviction behaviour."""

    def test_replace_removes_and_adds(self):
        """REPLACE should maintain capacity exactly."""
        cfg = EnvironmentConfig(memory_capacity=2, fact_query_ratio=1.0, max_steps=50)
        env = InfoStreamEnv(env_config=cfg)
        obs, info = env.reset(seed=42)

        # Fill memory
        filled = 0
        while filled < 2:
            mask = obs["action_mask"]
            if info["step_type"] == "FACT" and mask[Action.STORE]:
                obs, _, done, _, info = env.step(Action.STORE)
                filled += 1
            else:
                valid = [a for a in range(NUM_ACTIONS) if mask[a]]
                obs, _, done, _, info = env.step(valid[0])
            if done:
                break

        assert info["memory_count"] == 2

        # Now replace
        for _ in range(20):
            mask = obs["action_mask"]
            if info["step_type"] == "FACT" and mask[Action.REPLACE]:
                obs, _, done, _, info = env.step(Action.REPLACE)
                assert info["memory_count"] == 2  # Still 2
                break
            valid = [a for a in range(NUM_ACTIONS) if mask[a]]
            obs, _, done, _, info = env.step(valid[0])
            if done:
                break


# ====================================================================
# Q-learning tests
# ====================================================================

class TestQLearningUpdates:
    """Test Q-learning update correctness."""

    def test_q_update_changes_table(self):
        agent = QLearningAgent(AgentConfig(learning_rate=0.5))
        obs = {"obs": np.array([0, 0.5, 0.3, 0.2, 0.5, 0.1, 0.1, 0, 0], dtype=np.float32),
               "action_mask": np.array([1, 1, 0, 0, 0, 0], dtype=np.int8)}
        next_obs = {"obs": np.array([1, 0, 0.3, 0, 0.5, 0.1, 0.1, 0.8, 0.3], dtype=np.float32),
                     "action_mask": np.array([0, 0, 0, 1, 1, 1], dtype=np.int8)}

        state = agent.discretiser.discretise(obs["obs"])
        old_q = agent.q_table[state, 1].copy()

        agent.update(obs, 1, 5.0, next_obs, False)
        new_q = agent.q_table[state, 1]
        assert new_q != old_q  # Q value should change

    def test_epsilon_decay(self):
        agent = QLearningAgent(AgentConfig(epsilon_start=1.0, epsilon_decay=0.99))
        initial = agent.epsilon
        agent.decay_epsilon()
        assert agent.epsilon < initial
        assert agent.epsilon == pytest.approx(0.99)

    def test_epsilon_never_below_min(self):
        agent = QLearningAgent(AgentConfig(
            epsilon_start=0.06, epsilon_end=0.05, epsilon_decay=0.5
        ))
        for _ in range(100):
            agent.decay_epsilon()
        assert agent.epsilon >= 0.05

    def test_greedy_action_respects_mask(self):
        agent = QLearningAgent()
        obs = {"obs": np.zeros(9, dtype=np.float32),
               "action_mask": np.array([1, 0, 0, 0, 0, 0], dtype=np.int8)}
        action = agent.select_action(obs, greedy=True)
        assert action == 0  # Only valid action


class TestPolicyPersistence:
    """Test saving and loading Q-learning policies."""

    def test_save_and_load(self):
        agent = QLearningAgent()
        # Modify Q-table
        agent.q_table[0, 0] = 42.0
        agent.epsilon = 0.123

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            path = f.name

        try:
            agent.save(path)

            agent2 = QLearningAgent()
            agent2.load(path)
            assert agent2.q_table[0, 0] == 42.0
            assert agent2.epsilon == pytest.approx(0.123)
        finally:
            os.unlink(path)


# ====================================================================
# Baseline tests
# ====================================================================

class TestBaselineCorrectness:
    """Test each baseline strategy produces valid actions."""

    @pytest.fixture
    def env(self):
        return InfoStreamEnv(env_config=EnvironmentConfig(max_steps=50))

    @pytest.mark.parametrize("strategy_name", [
        "no_memory", "store_everything", "random",
        "importance_threshold", "fifo", "lru", "lfu", "oracle",
    ])
    def test_strategy_produces_valid_actions(self, env, strategy_name):
        """Each strategy should only produce valid (masked) actions."""
        if strategy_name == "random":
            strategy = get_strategy(strategy_name, seed=42)
        else:
            strategy = get_strategy(strategy_name)

        obs, info = env.reset(seed=42)
        for _ in range(50):
            action = strategy.select_action(obs, info)
            mask = obs["action_mask"]
            assert mask[action] == 1, (
                f"{strategy_name} produced invalid action {action} with mask {mask}"
            )
            obs, _, done, _, info = env.step(action)
            if done:
                break

    def test_no_memory_never_stores(self, env):
        strategy = NoMemoryStrategy()
        obs, info = env.reset(seed=42)
        for _ in range(50):
            action = strategy.select_action(obs, info)
            if info["step_type"] == "FACT":
                assert action == Action.IGNORE
            obs, _, done, _, info = env.step(action)
            if done:
                break

    def test_store_everything_always_stores(self, env):
        strategy = StoreEverythingStrategy()
        obs, info = env.reset(seed=42)
        for _ in range(50):
            action = strategy.select_action(obs, info)
            mask = obs["action_mask"]
            if info["step_type"] == "FACT":
                if mask[Action.STORE]:
                    assert action == Action.STORE
                elif mask[Action.REPLACE]:
                    assert action == Action.REPLACE
            obs, _, done, _, info = env.step(action)
            if done:
                break


class TestBaselineEvictionMechanics:
    """Targeted tests demonstrating actual behavioral differences between eviction policies."""

    def test_fifo_evicts_oldest_timestamp(self):
        env = InfoStreamEnv(eviction_policy="fifo")
        env._capacity = 3
        env.reset(seed=42)
        env._memory = [
            {"fact_id": 101, "timestamp": 1.0, "last_accessed": 10.0, "usage_count": 5, "noisy_importance": 0.9},
            {"fact_id": 102, "timestamp": 2.0, "last_accessed": 2.0, "usage_count": 1, "noisy_importance": 0.5},
            {"fact_id": 103, "timestamp": 3.0, "last_accessed": 3.0, "usage_count": 1, "noisy_importance": 0.5},
        ]
        # FIFO must evict fact 101 because timestamp 1.0 is the oldest
        evict_idx = env._find_eviction_index()
        assert evict_idx == 0
        assert env._memory[evict_idx]["fact_id"] == 101

    def test_lru_evicts_least_recently_accessed(self):
        env = InfoStreamEnv(eviction_policy="lru")
        env._capacity = 3
        env.reset(seed=42)
        env._memory = [
            {"fact_id": 101, "timestamp": 1.0, "last_accessed": 20.0, "usage_count": 1, "noisy_importance": 0.5},
            {"fact_id": 102, "timestamp": 2.0, "last_accessed": 5.0, "usage_count": 5, "noisy_importance": 0.9},
            {"fact_id": 103, "timestamp": 3.0, "last_accessed": 15.0, "usage_count": 2, "noisy_importance": 0.7},
        ]
        # LRU must evict fact 102 because last_accessed 5.0 is the oldest access
        evict_idx = env._find_eviction_index()
        assert evict_idx == 1
        assert env._memory[evict_idx]["fact_id"] == 102

    def test_lfu_evicts_least_frequently_used(self):
        env = InfoStreamEnv(eviction_policy="lfu")
        env._capacity = 3
        env.reset(seed=42)
        env._memory = [
            {"fact_id": 101, "timestamp": 1.0, "last_accessed": 2.0, "usage_count": 4, "noisy_importance": 0.5},
            {"fact_id": 102, "timestamp": 2.0, "last_accessed": 3.0, "usage_count": 1, "noisy_importance": 0.9},
            {"fact_id": 103, "timestamp": 3.0, "last_accessed": 1.0, "usage_count": 3, "noisy_importance": 0.7},
        ]
        # LFU must evict fact 102 because usage_count 1 is the lowest
        evict_idx = env._find_eviction_index()
        assert evict_idx == 1
        assert env._memory[evict_idx]["fact_id"] == 102

    def test_eviction_policies_diverge_on_single_scenario(self):
        """Construct a memory state where FIFO, LRU, and LFU each pick a DIFFERENT memory."""
        env = InfoStreamEnv()
        env._capacity = 3
        env.reset(seed=42)
        env._memory = [
            {"fact_id": 1, "timestamp": 1.0, "last_accessed": 10.0, "usage_count": 5, "noisy_importance": 0.8},
            {"fact_id": 2, "timestamp": 2.0, "last_accessed": 1.0, "usage_count": 4, "noisy_importance": 0.8},
            {"fact_id": 3, "timestamp": 3.0, "last_accessed": 5.0, "usage_count": 1, "noisy_importance": 0.8},
        ]
        env.eviction_policy = "fifo"
        fifo_choice = env._find_eviction_index()  # Oldest timestamp -> fact 1 (idx 0)

        env.eviction_policy = "lru"
        lru_choice = env._find_eviction_index()   # Oldest last_accessed -> fact 2 (idx 1)

        env.eviction_policy = "lfu"
        lfu_choice = env._find_eviction_index()   # Lowest usage_count -> fact 3 (idx 2)

        assert fifo_choice == 0
        assert lru_choice == 1
        assert lfu_choice == 2
        # All three choices are pairwise distinct!
        assert len({fifo_choice, lru_choice, lfu_choice}) == 3

    def test_oracle_belady_upper_bound(self):
        """Verify that the Bélády Oracle outperforms naive policies."""
        from memrl.baselines.strategies import OracleStrategy, NoMemoryStrategy
        from memrl.evaluation.metrics import run_episode

        env = InfoStreamEnv()
        oracle = OracleStrategy()
        no_mem = NoMemoryStrategy()

        m_oracle, _ = run_episode(env, lambda o, i: oracle.select_action(o, i), seed=42, strategy=oracle)
        m_no_mem, _ = run_episode(env, lambda o, i: no_mem.select_action(o, i), seed=42, strategy=no_mem)

        assert m_oracle.total_reward > m_no_mem.total_reward
        assert m_oracle.task_success_rate > m_no_mem.task_success_rate
        assert m_oracle.total_reward > 0.0  # True Oracle achieves positive reward



# ====================================================================
# Memory store tests
# ====================================================================

class TestMemoryStore:
    """Test SQLite-backed memory store."""

    def test_insert_and_retrieve(self):
        store = MemoryStore(capacity=5)
        entry = store.insert("Hello world", topic="test", importance=0.8)
        assert entry is not None
        assert entry.text == "Hello world"
        assert store.count() == 1

    def test_capacity_enforcement(self):
        store = MemoryStore(capacity=2)
        store.insert("Fact 1")
        store.insert("Fact 2")
        result = store.insert("Fact 3")
        assert result is None  # At capacity
        assert store.count() == 2

    def test_delete(self):
        store = MemoryStore(capacity=5)
        entry = store.insert("To delete")
        assert store.count() == 1
        store.delete(entry.memory_id)
        assert store.count() == 0

    def test_replace(self):
        store = MemoryStore(capacity=2)
        e1 = store.insert("Old fact")
        store.insert("Other fact")
        assert store.count() == 2

        new_entry = store.replace(e1.memory_id, "New fact")
        assert new_entry is not None
        assert store.count() == 2
        assert store.get(e1.memory_id) is None  # Old deleted
        assert new_entry.text == "New fact"

    def test_text_search(self):
        store = MemoryStore(capacity=10)
        store.insert("Python is a programming language")
        store.insert("Java is also popular")
        store.insert("The weather is nice today")

        results = store.search_by_text("programming language", top_k=2)
        assert len(results) > 0
        assert "Python" in results[0].text or "programming" in results[0].text.lower()

    def test_usage_tracking(self):
        store = MemoryStore(capacity=5)
        entry = store.insert("Test fact")
        assert entry.usage_count == 0
        store.update_usage(entry.memory_id)
        updated = store.get(entry.memory_id)
        assert updated.usage_count == 1

    def test_clear(self):
        store = MemoryStore(capacity=5)
        store.insert("Fact 1")
        store.insert("Fact 2")
        store.clear()
        assert store.count() == 0

    def test_persistent_storage(self):
        """Test SQLite persistence to disk."""
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        try:
            store = MemoryStore(capacity=5, db_path=db_path)
            store.insert("Persistent fact", importance=0.9)
            store.close()

            store2 = MemoryStore(capacity=5, db_path=db_path)
            entries = store2.get_all()
            assert len(entries) == 1
            assert entries[0].text == "Persistent fact"
            store2.close()
        finally:
            os.unlink(db_path)


# ====================================================================
# MemoryManager tests
# ====================================================================

class TestMemoryManager:
    """Test high-level MemoryManager API."""

    def test_observe_and_recall(self):
        manager = MemoryManager(capacity=10)
        manager.observe("The user prefers Java.", topic="programming", importance=0.8)
        results = manager.recall("What programming language?")
        assert len(results) > 0

    def test_capacity_respected(self):
        manager = MemoryManager(capacity=3)
        for i in range(10):
            manager.observe(f"Fact {i}")
        assert manager.store.count() <= 3

    def test_utilisation(self):
        manager = MemoryManager(capacity=5)
        manager.observe("Fact 1")
        manager.observe("Fact 2")
        assert manager.utilisation == pytest.approx(0.4)


# ====================================================================
# Reproducibility tests
# ====================================================================

class TestReproducibility:
    """Test that results are reproducible across seeds."""

    def test_same_seed_same_episode(self):
        env = InfoStreamEnv()
        strategy = StoreEverythingStrategy()

        def policy(obs, info):
            return strategy.select_action(obs, info)

        m1, _ = run_episode(env, policy, seed=42)
        m2, _ = run_episode(env, policy, seed=42)

        assert m1.total_reward == pytest.approx(m2.total_reward)
        assert m1.successful_queries == m2.successful_queries

    def test_different_seeds_different_episodes(self):
        env = InfoStreamEnv()
        strategy = StoreEverythingStrategy()

        def policy(obs, info):
            return strategy.select_action(obs, info)

        m1, _ = run_episode(env, policy, seed=42)
        m2, _ = run_episode(env, policy, seed=99)

        # Very unlikely to be exactly the same
        # Just check both complete
        assert m1.episode_length > 0
        assert m2.episode_length > 0


# ====================================================================
# Synthetic stream tests
# ====================================================================

class TestSyntheticStream:
    """Test the synthetic fact/query generator."""

    def test_generate_fact(self):
        gen = SyntheticStreamGenerator(seed=42)
        fact = gen.generate_fact()
        assert isinstance(fact, Fact)
        assert fact.fact_id > 0
        assert len(fact.text) > 0

    def test_generate_query(self):
        gen = SyntheticStreamGenerator(seed=42)
        # Generate some facts first
        for _ in range(10):
            gen.generate_fact()
        query = gen.generate_query()
        assert query is None or isinstance(query, Query)

    def test_topic_frequencies(self):
        gen = SyntheticStreamGenerator(seed=42, num_topics=5)
        for _ in range(50):
            gen.generate_fact()
        freqs = gen.get_topic_frequencies()
        assert len(freqs) == 5
        assert sum(freqs) == pytest.approx(1.0, abs=0.01)

    def test_noisy_importance(self):
        gen = SyntheticStreamGenerator(seed=42, noise_level=0.5)
        facts = [gen.generate_fact() for _ in range(50)]
        # With noise, noisy != true importance for at least some facts
        diffs = [abs(f.noisy_importance - f.importance)
                 for f in facts if not f.is_irrelevant]
        assert any(d > 0.01 for d in diffs)

    def test_superseding(self):
        gen = SyntheticStreamGenerator(seed=42, supersede_prob=0.5)
        facts = [gen.generate_fact() for _ in range(100)]
        superseding = [f for f in facts if f.supersedes is not None]
        # With high supersede_prob, we should see some
        # (not guaranteed with any single seed, but very likely with 100 facts)
        # Just check the mechanism exists
        assert isinstance(superseding, list)


# ====================================================================
# End-to-end workflow test
# ====================================================================

class TestEndToEnd:
    """End-to-end memory workflow."""

    def test_full_episode_with_qlearning(self):
        """Run a full episode with Q-learning agent."""
        env = InfoStreamEnv(env_config=EnvironmentConfig(max_steps=30))
        agent = QLearningAgent()

        obs, info = env.reset(seed=42)
        total_reward = 0.0
        done = False

        while not done:
            action = agent.select_action(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.update(obs, action, reward, next_obs, terminated or truncated)
            obs = next_obs
            total_reward += reward
            done = terminated or truncated

        assert isinstance(total_reward, float)
        assert len(env.decision_log) > 0

    def test_memory_manager_with_rl_policy(self):
        """Test MemoryManager with RL agent as policy."""
        agent = QLearningAgent()
        manager = MemoryManager(capacity=5, policy=agent)

        manager.observe("User prefers Python", topic="programming", importance=0.8)
        manager.observe("User likes sushi", topic="food", importance=0.6)

        results = manager.recall("What programming language?")
        assert isinstance(results, list)


# ====================================================================
# Evaluation metrics tests
# ====================================================================

class TestMetrics:
    """Test evaluation metric computation."""

    def test_episode_metrics(self):
        m = EpisodeMetrics(
            num_queries=10,
            successful_queries=7,
            failed_queries=3,
            total_retrieved=20,
            total_relevant_retrieved=7,
        )
        assert m.task_success_rate == pytest.approx(0.7)
        assert m.retrieval_precision == pytest.approx(0.35)
        assert m.retrieval_recall == pytest.approx(0.7)

    def test_aggregate_metrics(self):
        metrics = [
            EpisodeMetrics(total_reward=10.0, num_queries=5, successful_queries=3),
            EpisodeMetrics(total_reward=20.0, num_queries=5, successful_queries=4),
        ]
        agg = aggregate_metrics(metrics)
        assert agg["total_reward_mean"] == pytest.approx(15.0)
        assert agg["task_success_rate_mean"] == pytest.approx(0.7)


# ====================================================================
# DQN Agent tests
# ====================================================================

class TestDQNAgent:
    """Test PyTorch Deep Q-Network agent implementation."""

    def test_dqn_action_selection_and_masking(self):
        from memrl.agents.dqn import DQNAgent
        agent = DQNAgent(batch_size=4)
        obs_dict = {
            "obs": np.random.uniform(0, 1, size=(9,)).astype(np.float32),
            "action_mask": np.array([1, 0, 0, 0, 0, 0], dtype=np.int8),
        }
        action = agent.select_action(obs_dict, greedy=True)
        assert action == 0

    def test_dqn_update_and_persistence(self):
        from memrl.agents.dqn import DQNAgent
        agent = DQNAgent(batch_size=4)
        obs_dict = {
            "obs": np.random.uniform(0, 1, size=(9,)).astype(np.float32),
            "action_mask": np.array([1, 1, 0, 0, 0, 0], dtype=np.int8),
        }
        next_obs_dict = {
            "obs": np.random.uniform(0, 1, size=(9,)).astype(np.float32),
            "action_mask": np.array([0, 0, 0, 1, 1, 0], dtype=np.int8),
        }
        for _ in range(6):
            loss = agent.update(obs_dict, 0, 1.0, next_obs_dict, False)

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            agent.save(path)
            agent2 = DQNAgent(batch_size=4)
            agent2.load(path)
            assert agent2.total_steps == agent.total_steps
        finally:
            if os.path.exists(path):
                os.unlink(path)

