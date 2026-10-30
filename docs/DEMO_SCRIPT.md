# MemRL: Interactive Demonstration Walkthrough Script

This script provides an examiner, evaluator, or presenter with a step-by-step walkthrough to demonstrate the **MemRL** reinforcement-learning memory manager live.

---

## 1. Quick Launch Instructions

From the project root:

```bash
# Launch the interactive Streamlit application
streamlit run app/streamlit_app.py
```

The web dashboard opens automatically in your browser at `http://localhost:8501`.

---

## 2. Walkthrough Steps

### Step 1: Interactive Chat with RL Memory Manager
1. Navigate to **💬 Chat Interface** in the sidebar.
2. Observe the current Memory Capacity slider (default: `10`) and active LLM Provider (`Ollama` if running locally, or `MockProvider` if offline).
3. Type the following sequential messages into the chat:
   - **Message 1:** `"I am a software engineer and I always prefer Python for backend services."`
     - *Observation:* The agent observes the statement. In the right-hand panel (**Decision Log**), observe:
       `✅ STORE: I am a software engineer and I always prefer Python...`
     - Memory count increments to `1/10`.
   - **Message 2:** `"The weather outside in New York is cloudy and 18 degrees."`
     - *Observation:* The agent evaluates the message. Because it detects an irrelevant observation with low relevance to core topics, the decision log records:
       `⏭️ IGNORE: The weather outside in New York is cloudy...`
     - Memory count remains `1/10`.
   - **Message 3:** `"Which programming language should we use for our new backend service?"`
     - *Observation:* The agent detects a query.
     - The assistant responds: `"Based on my memory: I am a software engineer and I always prefer Python for backend services."`
     - Click the **📚 Memories used** dropdown below the response to inspect the exact memory retrieved by the RL policy.

### Step 2: Live Memory Inspector
1. Click on **🔍 Memory Inspector** in the sidebar.
2. Review the **Memory Utilisation** progress bar (`1/10`).
3. Check the **Decision Statistics** cards showing cumulative `Stores`, `Ignores`, and `Replaces`.
4. Inspect the **Stored Memories Table**:
   - `ID`: 1
   - `Text`: `"I am a software engineer and I always prefer Python for backend services."`
   - `Topic`: `programming`
   - `Importance`: `0.80`
   - `Usage`: `1` (incremented automatically when recalled in Step 1).

### Step 3: Demonstrating Cache Eviction (`REPLACE`)
1. Return to the Chat Interface or set Memory Capacity to `3`.
2. Enter 4 consecutive high-importance facts across different topics.
3. Observe how the 4th fact triggers:
   `🔄 REPLACE: [New fact] (Replaced ID: X)`
4. Note that memory never exceeds the capacity threshold of 3.

### Step 4: Baseline Strategy Comparison
1. Navigate to **📊 Baseline Comparison** in the sidebar.
2. View the interactive bar chart comparing **MemRL Q-Learning** against:
   - `no_memory`
   - `store_everything`
   - `random`
   - `importance_threshold`
   - `fifo`, `lru`, `lfu`
   - `oracle`
3. Point out:
   - MemRL's **highest retrieval precision (14.15%)**.
   - MemRL's **37.5% reduction in context cost** ($7.39$ vs $11.82$).
   - MemRL's **healthy memory headroom** ($66.6\%$ utilisation vs $92.6\%$ cache saturation).

### Step 5: Training Dashboard & Convergence
1. Navigate to **📈 Training Dashboard** in the sidebar.
2. Review the 4 interactive Plotly charts:
   - **Episode Rewards**: Raw reward fluctuations with 50-episode moving average demonstrating clear upward trajectory.
   - **Epsilon Decay**: Exploration rate decaying smoothly from $1.0$ to $0.05$.
   - **Evaluation Rewards**: Periodic greedy checkpoints on independent holdout trajectories.
   - **TD Error Convergence**: Mean absolute Bellman temporal difference error stabilizing as Q-values converge.

### Step 6: Parameter Sweeps & Sensitivity
1. Navigate to **🧪 Experiment Dashboard** in the sidebar.
2. Switch between tabs:
   - **Capacity Sweep ($C \in \{5, 10, 25\}$)**: Shows how agent scales from constrained buffer management to abundant retrieval optimization.
   - **Noise Sensitivity ($\sigma \in \{0.1, 0.5\}$)**: Demonstrates that MemRL maintains performance when importance scores are corrupted, whereas static thresholding degrades.
   - **Reward Sensitivity**: Shows adaptation under high storage costs vs low retrieval costs.

---

## 3. CLI Command Cheat Sheet for Examiners

```bash
# 1. Run all 54 unit tests
python3 -m pytest tests/test_memrl.py -v

# 2. Evaluate all baselines and MemRL (generates baseline_comparison.csv)
PYTHONPATH=. python3 experiments/evaluate.py --episodes 20

# 3. Train a fresh Q-learning agent
PYTHONPATH=. python3 experiments/train.py --episodes 2000

# 4. Run parameter sweeps across capacity, noise, and reward configs
PYTHONPATH=. python3 experiments/run_sweeps.py --episodes 1500

# 5. Generate all publication figures
PYTHONPATH=. python3 scripts/generate_plots.py
```
