# MemRL Research & Legacy Archive

This directory preserves early prototypes, exploratory experiments, and legacy research benchmarks developed during the exploration phases of MemRL:

- **`memrl_v2/`**: V2 prototype focusing on early PPO agents, stream synthesis, and initial memory bank experiments.
- **`memrl_v3/`**: V3 prototype exploring offline Double-DQN, temporal store representations, and transition rollouts.
- **`app/`**: Initial prototype Streamlit dashboard (`streamlit_app.py`, `memrl_v2_demo.py`).
- **`experiments/`**: Early offline training runs, parameter sweeps, and benchmark data.
- **`notebooks/`**: Exploratory Jupyter walkthroughs (`memrl_walkthrough.ipynb`).
- **`scripts/`**: Historical plotting and statistical analysis scripts.
- **`trained_policies/`**: Serialized tabular Q-values and checkpoints from initial evaluation runs.
- **`tests/`**: Unit tests verifying the V2 and V3 research prototypes.

The production MemRL product (the local memory daemon, knowledge engine, modern web dashboard, MCP server, and agent hooks) lives in `memrl/`, `web/`, and `integrations/`.
