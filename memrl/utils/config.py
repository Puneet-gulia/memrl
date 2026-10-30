"""Configuration dataclasses for MemRL."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class EnvironmentConfig:
    """Configuration for the MemRL Gymnasium environment."""

    # Memory budget
    memory_capacity: int = 10

    # Episode structure
    max_steps: int = 100
    num_topics: int = 5

    # Fact generation
    fact_query_ratio: float = 0.6  # Probability of fact vs query step
    noise_level: float = 0.2  # Noise in importance scores (0=clean, 1=very noisy)
    supersede_prob: float = 0.1  # Probability a new fact supersedes an old one
    irrelevant_prob: float = 0.15  # Probability of irrelevant/noisy facts

    # Topic distribution (Zipf-like skew)
    topic_skew: float = 1.5  # Higher = more skewed topic distribution

    # Query characteristics
    query_recency_bias: float = 0.3  # How much queries favour recent topics

    # Seed
    seed: Optional[int] = None


@dataclass
class RewardConfig:
    """Reward function weights."""

    # Outcome rewards
    query_success: float = 10.0  # Correctly answering a query
    query_failure: float = -8.0  # Required fact missing or not retrieved

    # Costs
    retrieval_cost: float = -0.1  # Per retrieved memory
    storage_cost: float = -0.02  # Per occupied slot per step

    # No artificial STORE bonus — value learned through future queries


@dataclass
class AgentConfig:
    """Configuration for Q-learning agent."""

    # Q-learning hyperparameters
    learning_rate: float = 0.1
    discount_factor: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995  # Multiplicative decay per episode

    # State discretisation bins
    importance_bins: int = 3
    frequency_bins: int = 3
    similarity_bins: int = 3
    utilisation_bins: int = 3
    age_bins: int = 2
    relevance_bins: int = 3

    # Training
    num_episodes: int = 2000
    eval_interval: int = 100
    eval_episodes: int = 20
    log_interval: int = 50

    # Policy persistence
    policy_path: str = "trained_policies/q_table.npz"


@dataclass
class MemoryConfig:
    """Configuration for memory management."""

    capacity: int = 10
    db_path: str = ":memory:"  # In-memory SQLite by default
    use_embeddings: bool = False  # Enable sentence-transformer embeddings
    embedding_model: str = "all-MiniLM-L6-v2"


@dataclass
class LLMConfig:
    """Configuration for LLM integration."""

    provider: str = "ollama"  # "ollama" or "api"
    model_name: str = "llama3.2"
    ollama_host: str = "http://localhost:11434"
    api_key: Optional[str] = None
    api_base_url: Optional[str] = None
    max_context_tokens: int = 4096
    temperature: float = 0.7


@dataclass
class ExperimentConfig:
    """Configuration for experiment sweeps."""

    seeds: list[int] = field(default_factory=lambda: [42, 123, 456, 789, 1024])
    capacities: list[int] = field(default_factory=lambda: [5, 10, 25])
    noise_levels: list[float] = field(default_factory=lambda: [0.1, 0.5])
    reward_configs: list[str] = field(
        default_factory=lambda: ["default", "high_storage_cost", "low_retrieval_cost"]
    )
    results_dir: str = "experiments/results"
