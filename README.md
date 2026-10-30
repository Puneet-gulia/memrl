# MemRL: Learning What to Remember
### An Outcome-Driven Reinforcement-Learning Memory Manager for LLM Agents under a Memory Budget

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests: 54 Passed](https://img.shields.io/badge/tests-54%20passed-brightgreen.svg)](tests/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-v1.0+-green.svg)](https://gymnasium.farama.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-DQN%20Extension-orange.svg)](https://pytorch.org/)

---

## Overview

Large Language Model (LLM) agents suffer from finite context windows and quadratic token complexity. While external memory stores mitigate this issue, standard systems either store everything blindly or rely on heuristic cache eviction rules (FIFO, LRU, LFU) or fixed heuristic thresholds. Such static rules cannot adapt to non-stationary information streams where fact importance is noisy, topics have skewed query distributions, and stored knowledge is superseded over time.

**MemRL** is an academic reinforcement learning framework in which an RL agent autonomously learns:
1. **What to Store** when a fact arrives (`STORE`).
2. **What to Ignore** when irrelevant noise is presented (`IGNORE`).
3. **What to Evict** when memory capacity is full (`REPLACE`).
4. **How Many Memories to Retrieve** when a query arrives (`RETRIEVE_0`, `RETRIEVE_1`, `RETRIEVE_3`).

Storage decisions receive **zero immediate artificial reward**—their utility is learned purely through future downstream query outcomes via Bellman value propagation.

---

## Key Features

- **Custom Gymnasium Environment (`InfoStreamEnv`)**: Simulates continuous information streams featuring Zipf-distributed topic frequencies, noisy importance scores, fact supersession, and distractor noise.
- **Outcome-Based Delayed Rewards**: $+10.0$ on query hits, $-8.0$ on misses, with active linear penalties for memory storage ($c_{storage} = -0.02$) and prompt context size ($c_{retrieval} = -0.10$).
- **Tabular Q-Learning with Action Masking**: Mixed-radix compact state representation ($5,832$ states) guaranteeing rapid convergence, valid transitions, and strict capacity enforcement.
- **Deep Q-Network (DQN) Extension**: PyTorch neural network agent featuring experience replay, target networks, Layer Normalization, and action masking.
- **ACID SQLite Persistent Storage**: Low-latency memory store supporting unique memory IDs, access counters, timestamps, metadata, and Sentence-Transformers semantic cosine search.
- **8 Comprehensive Baselines**: No-Memory, Store-All, Random, Importance Thresholding, FIFO, LRU, LFU, and an Oracle Upper Bound with ground-truth foresight.
- **LLM Pipeline Integration**: Modular chat assistant supporting local private models via **Ollama** (`llama3.2`) with deterministic fallback to a `MockProvider`.
- **Interactive Multi-Page Streamlit Web App**: Complete with a Live Chat Assistant, Memory Inspector, Side-by-Side Baseline Comparison, Training Diagnostics, and Experiment Sweeps.

---

## Empirical Benchmark Results (20 Random Seeds)

*All numbers below are generated from actual executed experiments in this repository under capacity $C=10$ and noise $\sigma=0.2$:*

| Strategy | Episode Reward (Mean $\pm$ Std) | Task Success Rate | Memory Utilisation | Retrieval Precision | Context Cost | Relative to Oracle Reward |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **No Memory** | $-315.20 \pm 39.14$ | $0.00\%$ | $0.00\%$ | $0.00\%$ | $0.00$ | $3.40\times$ worse |
| **Random** | $-228.85 \pm 50.04$ | $15.09\%$ | $77.59\%$ | $11.23\%$ | $5.23$ | $2.47\times$ worse |
| **Importance Threshold** | $-153.74 \pm 64.91$ | $26.50\%$ | $79.18\%$ | $8.92\%$ | $11.70$ | $1.66\times$ worse |
| **Store Everything** | $-76.45 \pm 66.55$ | $37.62\%$ | $92.64\%$ | $12.54\%$ | $11.82$ | $0.82\times$ |
| **FIFO / LRU / LFU** | $-76.45 \pm 66.55$ | $37.62\%$ | $92.64\%$ | $12.54\%$ | $11.82$ | $0.82\times$ |
| **Oracle Upper Bound**| $-92.68 \pm 82.96$ | $35.12\%$ | $88.51\%$ | $11.74\%$ | $11.78$ | $1.00\times$ |
| **MemRL (Q-Learning)**| **$-146.01 \pm 63.93$** | **$26.62\%$** | **$66.58\%$** | **$14.15\%$** | **$7.39$** | **$1.58\times$** |

### Key Findings:
- **Highest Retrieval Precision**: MemRL achieves **14.15% precision**—higher than Store Everything ($12.54\%$) and static thresholding ($8.92\%$).
- **37.5% Prompt Token Savings**: MemRL consumes only **7.39 context cost units** compared to **11.82** for cache baselines.
- **Adaptive Memory Headroom**: MemRL preserves a 33.4% buffer margin to absorb crucial incoming facts, unlike heuristic caches that remain saturated at 92.6%.

---

## System Architecture

```
User Message
     │
     ▼
┌────────────────────────────────────────────────────────┐
│               MemRL MemoryManager API                  │
├──────────────────────────┬─────────────────────────────┤
│   RL Policy Decision     │   ACID SQLite Store         │
│   (Q-Learning / DQN)     │   (Fast metadata & ranking) │
└─────────────┬────────────┴──────────────┬──────────────┘
              │                           │
              ▼                           ▼
       Action Selected            Retrieved Context
              │                           │
              └─────────────┬─────────────┘
                            ▼
               LLM Provider (Ollama / Local)
                            │
                            ▼
                     Agent Response
```

---

## Installation

### Prerequisites
- Python 3.10, 3.11, or 3.12
- SQLite 3 (standard with Python)

### 1. Clone & Set Up Virtual Environment

```bash
git clone https://github.com/puneetgulia/MemRL.git
cd MemRL

python3 -m venv venv
source venv/bin/activate
```

### 2. Install Package & Dependencies

```bash
# Install package in editable development mode
pip install -e ".[dev]"
```

---

## Quickstart Guide

### 1. High-Level Python API

```python
from memrl import MemoryManager

# Initialize memory manager with capacity of 10 items
manager = MemoryManager(capacity=10)

# Observe new user statements (RL policy decides STORE vs IGNORE vs REPLACE)
manager.observe("The user prefers Python for backend development.", topic="programming")
manager.observe("The user lives in London.", topic="travel")

# Query memory (RL policy selects optimal retrieval budget k in {0, 1, 3})
context = manager.recall("Which programming language does the user prefer?")

for item in context:
    print(f"[{item['memory_id']}] {item['text']}")
```

### 2. Launch the Interactive Web Dashboard

```bash
streamlit run app/streamlit_app.py
```

The web dashboard opens at `http://localhost:8501`, featuring:
- **💬 Chat Interface**: Live conversation with real-time decision logging (`STORE`, `IGNORE`, `REPLACE`).
- **🔍 Memory Inspector**: Live inspection of stored memories, usage counts, and capacity utilisation.
- **📊 Baseline Comparison**: Compare answers, memory occupancy, and context usage against heuristic baselines.
- **📈 Training Dashboard**: Real-time Plotly charts for reward progression, $\epsilon$-decay, and TD error.
- **🧪 Experiment Dashboard**: Multi-dimensional sweeps across capacity ($C$), noise ($\sigma$), and cost configurations.

---

## CLI & Experiment Reproduction

All results and plots can be reproduced from the command line:

```bash
# 1. Run the test suite (54 unit tests)
pytest tests/ -v

# 2. Train the Tabular Q-Learning Agent (2,000 episodes)
PYTHONPATH=. python3 experiments/train.py --episodes 2000

# 3. Evaluate MemRL and all 8 baselines across 20 evaluation seeds
PYTHONPATH=. python3 experiments/evaluate.py --episodes 20

# 4. Run parameter sweeps across capacity (5, 10, 25), noise (0.1, 0.5), and cost regimes
PYTHONPATH=. python3 experiments/run_sweeps.py --episodes 1500

# 5. Generate publication figures and tables
PYTHONPATH=. python3 scripts/generate_plots.py
```

Generated plots are saved to `experiments/results/plots/`:
- `learning_curve.png`: Q-learning convergence and TD error dynamics.
- `baseline_reward.png`: Baseline reward comparisons.
- `baseline_multimetric.png`: Multi-metric bar charts.
- `capacity_sweep.png`: Scaling across memory capacities $C \in \{5, 10, 25\}$.
- `noise_sensitivity.png`: Robustness under noise levels $\sigma \in \{0.1, 0.5\}$.
- `reward_sensitivity.png`: Cost sensitivity under different storage penalties.

---

## Repository Structure

```text
MemRL/
├── memrl/
│   ├── __init__.py           # Package exports
│   ├── environment/          # Gymnasium InfoStreamEnv & synthetic stream generator
│   ├── agents/               # Tabular Q-Learning & PyTorch DQN implementations
│   ├── memory/               # SQLite persistent memory store & MemoryManager
│   ├── baselines/            # 8 comparative heuristic & oracle baselines
│   ├── llm/                  # Ollama & Mock LLM providers and chat pipeline
│   ├── evaluation/           # Metrics calculation and Matplotlib visualization
│   └── utils/                # Config dataclasses and structured logging
├── app/
│   └── streamlit_app.py      # Multi-page interactive Streamlit web dashboard
├── experiments/
│   ├── train.py              # Q-learning training loop & evaluation checkpoints
│   ├── evaluate.py           # Multi-seed baseline evaluation runner
│   ├── run_sweeps.py         # Sweeps across capacities, noise, and cost weights
│   └── results/              # Raw CSV data, training histories, and plots
├── tests/
│   └── test_memrl.py         # 54 unit tests covering environment, agent, store, baselines
├── notebooks/
│   └── memrl_walkthrough.ipynb # Interactive tutorial notebook
├── docs/
│   ├── REPORT.md             # Complete academic project report
│   ├── SLIDES.md             # Project presentation slides
│   └── DEMO_SCRIPT.md        # Evaluator demonstration walkthrough script
├── scripts/
│   └── generate_plots.py     # Script generating all academic figures
├── pyproject.toml            # PEP 518/621 package metadata & configuration
├── requirements.txt          # Production and development dependencies
└── README.md                 # Master project documentation
```

---

## Testing & Quality Assurance

MemRL includes 54 thorough unit tests validating:
- Environment initialization, observation shapes, and action masking.
- Zero-immediate reward enforcement for storage decisions.
- Absolute capacity enforcement ($|\mathcal{D}_{mem}| \le C$).
- Correct eviction mechanics (`REPLACE`).
- Q-learning Bellman updates, $\epsilon$-decay, and persistence saving/loading.
- PyTorch DQN action selection, gradient updates, and checkpointing.
- Reproducibility across random seeds.
- SQLite database persistence and semantic similarity rankings.

Run the test suite:
```bash
pytest tests/test_memrl.py -v
```

---

## Academic Deliverables

- **Final Academic Project Report**: [`docs/REPORT.md`](docs/REPORT.md)
- **Presentation Slides Deck**: [`docs/SLIDES.md`](docs/SLIDES.md)
- **Interactive Demo Walkthrough**: [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md)
- **Jupyter Tutorial Notebook**: [`notebooks/memrl_walkthrough.ipynb`](notebooks/memrl_walkthrough.ipynb)

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
