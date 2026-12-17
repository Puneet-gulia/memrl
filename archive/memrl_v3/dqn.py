"""Candidate-relative Double DQN.

One shared MLP scores reject, the free seat, and every resident. Replay stores
the feature rows of the next candidate, so the bootstrap is not computed
against the candidate that was just accepted or rejected.
"""

from __future__ import annotations

import random
from collections import deque

import numpy as np
import torch
from torch import nn

from memrl_v3.features import FEATURE_DIM, ActionSet, masked_argmax
from memrl_v3.rollout import GAMMA, DecisionPolicy, Transition


class Scorer(nn.Module):
    """``Q(victim, candidate, global)`` as one hidden layer of width 64."""

    def __init__(self, dim: int = FEATURE_DIM, hidden: int = 64) -> None:
        super().__init__()
        if hidden < 1:
            raise ValueError("hidden width must be positive")
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(features))).squeeze(-1)


class Replay:
    def __init__(self, capacity: int, rng: np.random.Generator) -> None:
        if capacity < 1:
            raise ValueError("replay capacity must be positive")
        self.capacity = capacity
        self.rng = rng
        self.items: deque[Transition] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.items)

    def add(self, transition: Transition) -> None:
        self.items.append(transition)

    def sample(self, batch_size: int) -> list[Transition]:
        if batch_size > len(self.items):
            raise RuntimeError("replay does not contain a full batch")
        picked = self.rng.choice(len(self.items), size=batch_size, replace=False)
        return [self.items[int(index)] for index in picked]


class Greedy(DecisionPolicy):
    """Evaluation wrapper. Validation episodes do not enter replay."""

    def __init__(self, agent: "DoubleDQN") -> None:
        self.agent = agent

    def act(self, actions: ActionSet, explore: bool) -> int:
        return self.agent.act(actions, explore=False)

    def last_values(self) -> list[float] | None:
        return self.agent.last_values()


class DoubleDQN(DecisionPolicy):
    """ε-greedy shared scorer with a target network and Huber updates."""

    def __init__(
        self,
        seed: int,
        hidden: int = 64,
        lr: float = 1e-3,
        gamma: float = GAMMA,
        replay_capacity: int = 50_000,
        batch_size: int = 64,
        target_interval: int = 250,
        grad_clip: float = 1.0,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        warmup: int = 500,
    ) -> None:
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_interval = target_interval
        self.grad_clip = grad_clip
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.warmup = warmup
        self.epsilon = epsilon_start
        self.updates = 0
        self.grad_pre_sum = 0.0
        self.grad_post_sum = 0.0
        self.grad_clips = 0
        self.grad_steps = 0
        self._last_q: list[float] | None = None
        self._py_rng = random.Random(seed)
        torch.manual_seed(seed)
        self.online = Scorer(FEATURE_DIM, hidden)
        self.target = Scorer(FEATURE_DIM, hidden)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.replay = Replay(replay_capacity, np.random.default_rng(seed))

    def set_epsilon(self, episode: int, episode_budget: int) -> None:
        if episode_budget <= 1:
            self.epsilon = self.epsilon_end
            return
        fraction = min(1.0, episode / float(episode_budget - 1))
        self.epsilon = self.epsilon_start + (self.epsilon_end - self.epsilon_start) * fraction

    def act(self, actions: ActionSet, explore: bool) -> int:
        self.online.eval()
        with torch.no_grad():
            values = self.online(torch.from_numpy(actions.features)).numpy()
        self._last_q = [float(value) for value in values]
        if explore and self._py_rng.random() < self.epsilon:
            legal = [index for index, allowed in enumerate(actions.mask) if allowed]
            return self._py_rng.choice(legal)
        return masked_argmax(values, actions.mask)

    def last_values(self) -> list[float] | None:
        return self._last_q

    def observe(self, transition: Transition) -> float | None:
        self.replay.add(transition)
        if len(self.replay) < max(self.batch_size, self.warmup):
            return None
        return self._update()

    def _update(self) -> float:
        batch = self.replay.sample(self.batch_size)
        chosen = torch.from_numpy(np.stack([item.chosen for item in batch]))
        target = self.td_targets(batch)
        self.online.train()
        predicted = self.online(chosen)
        loss = nn.functional.smooth_l1_loss(predicted, target.detach())
        self.optimizer.zero_grad()
        loss.backward()
        pre_clip = float(torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip))
        post_clip = pre_clip if pre_clip <= self.grad_clip else float(self.grad_clip)
        self.grad_pre_sum += pre_clip
        self.grad_post_sum += post_clip
        self.grad_steps += 1
        if pre_clip > self.grad_clip:
            self.grad_clips += 1
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.detach())

    def td_targets(self, batch: list[Transition]) -> torch.Tensor:
        """Semi-Markov Double DQN targets for a replay batch."""
        reward = torch.tensor([item.reward for item in batch], dtype=torch.float32)
        discount = torch.tensor([item.discount for item in batch], dtype=torch.float32)
        done = torch.tensor([item.done for item in batch], dtype=torch.bool)
        bootstrap = self._bootstrap(batch)
        return torch.where(done, reward, reward + discount * bootstrap)

    def _bootstrap(self, batch: list[Transition]) -> torch.Tensor:
        """Target Q at the online network's argmax, for the next candidate."""
        live = [item for item in batch if not item.done]
        values = torch.zeros(len(batch), dtype=torch.float32)
        if not live:
            return values
        width = max(item.next_features.shape[0] for item in live)
        dim = live[0].next_features.shape[1]
        padded = torch.zeros(len(batch), width, dim)
        mask = torch.zeros(len(batch), width, dtype=torch.bool)
        for row, item in enumerate(batch):
            if item.done or item.next_features is None:
                continue
            count = item.next_features.shape[0]
            padded[row, :count] = torch.from_numpy(item.next_features)
            mask[row, :count] = True
        flat = padded.reshape(len(batch) * width, dim)
        with torch.no_grad():
            online_q = self.online(flat).reshape(len(batch), width)
            target_q = self.target(flat).reshape(len(batch), width)
        online_q = online_q.masked_fill(~mask, -1e9)
        action = online_q.argmax(dim=1)
        chosen = target_q.gather(1, action.unsqueeze(1)).squeeze(1)
        return chosen * mask.any(dim=1).float()
