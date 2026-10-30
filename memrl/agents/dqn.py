"""Deep Q-Network (DQN) agent for MemRL.

Implements Deep Q-learning with:
- PyTorch neural network function approximator
- Action masking for valid memory actions
- Experience replay buffer
- Target network updates
- Epsilon-greedy exploration with decay
"""

from __future__ import annotations

import collections
import logging
import random
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from memrl.environment.info_stream_env import NUM_ACTIONS, OBS_DIM, Action, StepType
from memrl.utils.config import AgentConfig

logger = logging.getLogger("memrl.agents.dqn")


class QNetwork(nn.Module):
    """Deep Q-Network predicting Q-values for all discrete actions."""

    def __init__(self, obs_dim: int = OBS_DIM, num_actions: int = NUM_ACTIONS, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Experience replay buffer for DQN."""

    def __init__(self, capacity: int = 50000):
        self.buffer = collections.deque(maxlen=capacity)

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        next_mask: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.append((obs, action, reward, next_obs, next_mask, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        obs, actions, rewards, next_obs, next_masks, dones = zip(*batch)
        return (
            torch.tensor(np.array(obs), dtype=torch.float32),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(np.array(next_obs), dtype=torch.float32),
            torch.tensor(np.array(next_masks), dtype=torch.float32),
            torch.tensor(dones, dtype=torch.float32),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    """PyTorch Deep Q-Network Agent for MemRL."""

    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        lr: float = 1e-3,
        batch_size: int = 64,
        gamma: float = 0.95,
        target_update_freq: int = 200,
        buffer_size: int = 20000,
        device: Optional[str] = None,
    ):
        self.config = config or AgentConfig()
        self.lr = lr
        self.batch_size = batch_size
        self.gamma = gamma
        self.target_update_freq = target_update_freq
        self.epsilon = self.config.epsilon_start
        self.epsilon_min = self.config.epsilon_end
        self.epsilon_decay = self.config.epsilon_decay

        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.policy_net = QNetwork().to(self.device)
        self.target_net = QNetwork().to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.AdamW(self.policy_net.parameters(), lr=self.lr, weight_decay=1e-4)
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss
        self.memory = ReplayBuffer(capacity=buffer_size)

        self.training = True
        self.total_steps = 0
        self.episodes_trained = 0
        self._episode_rewards: list[float] = []
        self._losses: list[float] = []

    def select_action(self, obs_dict: dict[str, np.ndarray], greedy: bool = False) -> int:
        """Select an action using epsilon-greedy with action masking."""
        obs = obs_dict["obs"]
        mask = obs_dict["action_mask"]
        valid_actions = [a for a in range(NUM_ACTIONS) if mask[a] == 1]
        if not valid_actions:
            return 0

        if not greedy and self.training and random.random() < self.epsilon:
            return random.choice(valid_actions)

        self.policy_net.eval()
        with torch.no_grad():
            t_obs = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_values = self.policy_net(t_obs).squeeze(0).cpu().numpy()

        for a in range(NUM_ACTIONS):
            if mask[a] == 0:
                q_values[a] = -1e9

        best_action = int(np.argmax(q_values))
        if mask[best_action] == 0:
            best_action = valid_actions[0]
        return best_action

    def update(
        self,
        obs_dict: dict[str, np.ndarray],
        action: int,
        reward: float,
        next_obs_dict: dict[str, np.ndarray],
        done: bool,
    ) -> float:
        """Store transition in replay buffer and train a batch if ready."""
        obs = obs_dict["obs"]
        next_obs = next_obs_dict["obs"]
        next_mask = next_obs_dict["action_mask"]

        self.memory.push(obs, action, reward, next_obs, next_mask, done)
        self.total_steps += 1

        if len(self.memory) < self.batch_size:
            return 0.0

        b_obs, b_actions, b_rewards, b_next_obs, b_next_masks, b_dones = self.memory.sample(self.batch_size)
        b_obs = b_obs.to(self.device)
        b_actions = b_actions.unsqueeze(1).to(self.device)
        b_rewards = b_rewards.unsqueeze(1).to(self.device)
        b_next_obs = b_next_obs.to(self.device)
        b_next_masks = b_next_masks.to(self.device)
        b_dones = b_dones.unsqueeze(1).to(self.device)

        self.policy_net.train()
        q_eval = self.policy_net(b_obs).gather(1, b_actions)

        with torch.no_grad():
            next_q = self.target_net(b_next_obs)
            # Mask out invalid next actions by subtracting large constant
            invalid_mask = (1.0 - b_next_masks) * 1e9
            masked_next_q = next_q - invalid_mask
            max_next_q = masked_next_q.max(1, keepdim=True)[0]
            # If all masked or invalid, clamp to 0
            max_next_q[max_next_q < -1e8] = 0.0
            q_target = b_rewards + (1.0 - b_dones) * self.gamma * max_next_q

        loss = self.loss_fn(q_eval, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        if self.total_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        loss_val = float(loss.item())
        self._losses.append(loss_val)
        return loss_val

    def decay_epsilon(self) -> None:
        """Decay exploration rate after an episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        self.episodes_trained += 1

    def train_mode(self) -> None:
        self.training = True
        self.policy_net.train()

    def eval_mode(self) -> None:
        self.training = False
        self.policy_net.eval()

    def log_episode(self, reward: float, length: int) -> None:
        self._episode_rewards.append(reward)

    def save(self, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "policy_net": self.policy_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "epsilon": self.epsilon,
                "episodes_trained": self.episodes_trained,
                "total_steps": self.total_steps,
            },
            p,
        )
        logger.info("DQN checkpoint saved to %s", path)

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.epsilon = checkpoint.get("epsilon", self.epsilon_min)
        self.episodes_trained = checkpoint.get("episodes_trained", 0)
        self.total_steps = checkpoint.get("total_steps", 0)
        logger.info("DQN checkpoint loaded from %s", path)

    def decide_storage(self, text: str, topic: str, importance: float, memory_store: Any) -> str:
        """Integration interface for MemoryManager."""
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[0] = 0.0  # FACT step
        obs[1] = importance
        obs[2] = 0.3
        obs[3] = 0.3
        obs[4] = memory_store.count() / max(1, memory_store.capacity)

        mask = np.zeros(NUM_ACTIONS, dtype=np.int8)
        mask[Action.IGNORE] = 1
        if not memory_store.is_full():
            mask[Action.STORE] = 1
        if memory_store.count() > 0:
            mask[Action.REPLACE] = 1

        obs_dict = {"obs": obs, "action_mask": mask}
        action = self.select_action(obs_dict, greedy=not self.training)
        return {Action.IGNORE: "ignore", Action.STORE: "store", Action.REPLACE: "replace"}.get(
            Action(action), "ignore"
        )

    def decide_retrieval(self, query: str, memory_store: Any) -> int:
        """Integration interface for MemoryManager."""
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[0] = 1.0  # QUERY step
        obs[4] = memory_store.count() / max(1, memory_store.capacity)

        mask = np.zeros(NUM_ACTIONS, dtype=np.int8)
        mask[Action.RETRIEVE_0] = 1
        if memory_store.count() > 0:
            mask[Action.RETRIEVE_1] = 1
            mask[Action.RETRIEVE_3] = 1

        obs_dict = {"obs": obs, "action_mask": mask}
        action = self.select_action(obs_dict, greedy=not self.training)
        return {Action.RETRIEVE_0: 0, Action.RETRIEVE_1: 1, Action.RETRIEVE_3: 3}.get(
            Action(action), 1
        )
