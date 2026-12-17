"""PPO wiring: legal actions, fact-only actor loss, query reward in the return."""

import numpy as np
import torch

from memrl_v2.config import RunConfig
from memrl_v2.env import MemoryEnv
from memrl_v2.ppo import PPOAgent, compute_gae, ppo_objective, stack_episodes, collect_episode
from memrl_v2.ranker import RetrievalRanker
from memrl_v2.utility import UtilityEstimator


def test_gae_carries_a_later_query_reward_to_earlier_steps():
    rewards = np.asarray([0.0, 0.0, 1.0], dtype=np.float32)
    values = np.zeros(3, dtype=np.float32)
    advantages, returns = compute_gae(rewards, values, gamma=0.99, gae_lambda=1.0)
    assert abs(float(returns[2]) - 1.0) < 1e-5
    assert abs(float(returns[1]) - 0.99) < 1e-5
    assert abs(float(returns[0]) - 0.99 ** 2) < 1e-5


def test_actor_loss_ignores_query_steps():
    logp = torch.tensor([0.05, -0.05], requires_grad=True)
    old = torch.zeros(2)
    advantages = torch.tensor([1.0, 1.0])
    entropy = torch.tensor([0.5, 0.5])
    values = torch.tensor([0.0, 0.0], requires_grad=True)
    returns = torch.tensor([1.0, 1.0])
    is_fact = torch.tensor([True, False])
    loss, actor, _critic = ppo_objective(
        logp, old, advantages, entropy, values, returns, is_fact, 0.2, 0.01, 0.5
    )
    loss.backward()
    assert logp.grad is not None
    assert abs(float(logp.grad[1])) < 1e-8
    assert abs(float(logp.grad[0])) > 0.0
    assert torch.isfinite(actor)


def test_variants_differ_by_two_features_and_utility_stays_frozen():
    cfg = RunConfig(memory_capacity=4, max_steps=30, ppo_epochs=1, ppo_minibatch=64)
    estimator = UtilityEstimator.create_untrained(cfg)
    before = float(sum(p.detach().abs().sum() for p in estimator.model.parameters()))
    plain = PPOAgent(cfg, with_utility=False)
    utility = PPOAgent(cfg, with_utility=True, estimator=estimator)
    assert utility.item_dim == plain.item_dim + 2
    env = MemoryEnv(cfg, RetrievalRanker.create_untrained(cfg))
    episode, _stats = collect_episode(env, plain, 0, "stationary")
    rollout = stack_episodes([episode])
    plain.update(rollout, seed=0)
    after = float(sum(p.detach().abs().sum() for p in estimator.model.parameters()))
    assert before == after
    actions = rollout.actions[rollout.is_fact]
    assert int(actions.min()) >= 0
    assert int(actions.max()) <= cfg.memory_capacity
    assert float(rollout.rewards[rollout.is_fact].sum()) == 0.0
    assert (~rollout.is_fact).any()
