"""MemRL — Interactive Streamlit Application.

Provides:
A. Chat interface with LLM-managed memory
B. Memory inspector
C. Baseline comparison
D. Training dashboard
E. Experiment dashboard
"""

import json
import sys
from pathlib import Path

import streamlit as st
import numpy as np
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from memrl.memory.manager import MemoryManager
from memrl.agents.q_learning import QLearningAgent
from memrl.llm.provider import ChatAssistant, MockProvider, OllamaProvider
from memrl.utils.config import AgentConfig, LLMConfig, MemoryConfig


st.set_page_config(
    page_title="MemRL — Learning What to Remember",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main():
    st.title("🧠 MemRL: Learning What to Remember")
    st.markdown(
        "An RL-powered memory manager for LLM agents operating under a fixed memory budget."
    )

    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        [
            "💬 Chat Interface",
            "🔍 Memory Inspector",
            "📊 Baseline Comparison",
            "📈 Training Dashboard",
            "🧪 Experiment Dashboard",
        ],
    )

    if page == "💬 Chat Interface":
        chat_page()
    elif page == "🔍 Memory Inspector":
        memory_inspector_page()
    elif page == "📊 Baseline Comparison":
        baseline_comparison_page()
    elif page == "📈 Training Dashboard":
        training_dashboard_page()
    elif page == "🧪 Experiment Dashboard":
        experiment_dashboard_page()


# ────────────────────────────────────────────────────────────────
# A. Chat Interface
# ────────────────────────────────────────────────────────────────

def _get_assistant():
    """Get or create the chat assistant."""
    if "assistant" not in st.session_state:
        capacity = st.session_state.get("memory_capacity", 10)

        # Try to load trained policy
        agent = QLearningAgent(AgentConfig(
            importance_bins=3, frequency_bins=3, similarity_bins=3,
            utilisation_bins=3, age_bins=2, relevance_bins=3,
        ))
        policy_path = project_root / "trained_policies" / "q_table.npz"
        if policy_path.exists():
            try:
                agent.load(str(policy_path))
                agent.eval_mode()
            except Exception:
                pass

        manager = MemoryManager(capacity=capacity, policy=agent)

        # Try Ollama, fall back to mock
        try:
            ollama_provider = OllamaProvider(LLMConfig())
            if ollama_provider.is_available():
                llm = ollama_provider
            else:
                llm = MockProvider()
        except Exception:
            llm = MockProvider()

        st.session_state.assistant = ChatAssistant(
            memory_manager=manager,
            llm_provider=llm,
        )
    return st.session_state.assistant


def chat_page():
    st.header("💬 Chat with RL-Managed Memory")

    col1, col2 = st.columns([2, 1])

    with col1:
        # Memory capacity setting
        capacity = st.slider("Memory Capacity", 3, 30, 10, key="memory_capacity")

        if st.button("🔄 Reset Conversation"):
            if "assistant" in st.session_state:
                del st.session_state.assistant
            if "messages" in st.session_state:
                st.session_state.messages = []
            st.rerun()

        assistant = _get_assistant()

        st.caption(f"LLM Provider: **{assistant.llm.name}** | "
                   f"Memory: {assistant.memory.store.count()}/{assistant.memory.store.capacity}")

        # Chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                if msg.get("memories_used"):
                    with st.expander("📚 Memories used"):
                        for m in msg["memories_used"]:
                            st.caption(f"• {m['text']}")

        # Chat input
        if prompt := st.chat_input("Send a message..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.write(prompt)

            result = assistant.chat(prompt)

            st.session_state.messages.append({
                "role": "assistant",
                "content": result["response"],
                "memories_used": result["memories_used"],
                "decision": result["decision"],
            })

            with st.chat_message("assistant"):
                st.write(result["response"])
                if result["memories_used"]:
                    with st.expander("📚 Memories used"):
                        for m in result["memories_used"]:
                            st.caption(f"• {m['text']}")

    with col2:
        st.subheader("📝 Decision Log")
        assistant = _get_assistant()
        for dec in reversed(assistant.memory.decision_log[-20:]):
            action = dec.get("action", "?")
            text = dec.get("text", "")[:60]
            if action == "store":
                st.success(f"✅ STORE: {text}")
            elif action == "replace":
                st.warning(f"🔄 REPLACE: {text}")
            elif action == "ignore":
                st.info(f"⏭️ IGNORE: {text}")

        st.subheader("🧠 Current Memory")
        for mem in assistant.memory.memories:
            st.caption(f"[{mem['memory_id']}] {mem['text'][:50]}...")


# ────────────────────────────────────────────────────────────────
# B. Memory Inspector
# ────────────────────────────────────────────────────────────────

def memory_inspector_page():
    st.header("🔍 Memory Inspector")

    assistant = _get_assistant()
    store = assistant.memory.store

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Memory Utilisation")
        count = store.count()
        cap = store.capacity
        st.progress(count / max(1, cap))
        st.metric("Occupied", f"{count}/{cap}", delta=None)

    with col2:
        st.subheader("Decision Statistics")
        log = assistant.memory.decision_log
        stores = sum(1 for d in log if d.get("action") == "store")
        ignores = sum(1 for d in log if d.get("action") == "ignore")
        replaces = sum(1 for d in log if d.get("action") == "replace")
        st.metric("Stores", stores)
        st.metric("Ignores", ignores)
        st.metric("Replaces", replaces)

    st.subheader("Stored Memories")
    memories = store.get_all()
    if memories:
        data = []
        for m in memories:
            data.append({
                "ID": m.memory_id,
                "Text": m.text[:80],
                "Topic": m.topic,
                "Importance": f"{m.importance:.2f}",
                "Usage": m.usage_count,
                "Age": f"{m.timestamp:.0f}",
            })
        st.dataframe(pd.DataFrame(data), use_container_width=True)
    else:
        st.info("No memories stored yet. Start chatting!")


# ────────────────────────────────────────────────────────────────
# C. Baseline Comparison
# ────────────────────────────────────────────────────────────────

def baseline_comparison_page():
    st.header("📊 Baseline Comparison")
    st.markdown("Compare MemRL against baseline strategies on the same evaluation episodes.")

    results_path = project_root / "experiments" / "results" / "baseline_comparison.csv"

    if results_path.exists():
        df = pd.read_csv(results_path)
        _display_comparison(df)
    else:
        st.info("No pre-computed results found. Running quick evaluation...")
        if st.button("Run Baseline Evaluation"):
            with st.spinner("Evaluating all strategies..."):
                from experiments.evaluate import evaluate_all
                from memrl.utils.config import EnvironmentConfig, RewardConfig

                df = evaluate_all(
                    EnvironmentConfig(),
                    RewardConfig(),
                    agent_path=str(project_root / "trained_policies" / "q_table.npz"),
                    num_episodes=10,
                )
                df.to_csv(results_path, index=False)
                _display_comparison(df)


def _display_comparison(df: pd.DataFrame):
    """Display baseline comparison charts."""
    import plotly.express as px

    metric_cols = [c for c in df.columns if c.endswith("_mean")]

    if "total_reward_mean" in df.columns:
        fig = px.bar(df, x="strategy", y="total_reward_mean",
                     error_y="total_reward_std" if "total_reward_std" in df.columns else None,
                     title="Average Episode Reward",
                     color="strategy")
        st.plotly_chart(fig, use_container_width=True)

    if "task_success_rate_mean" in df.columns:
        fig = px.bar(df, x="strategy", y="task_success_rate_mean",
                     title="Task Success Rate",
                     color="strategy")
        st.plotly_chart(fig, use_container_width=True)

    # Results table
    st.subheader("Full Results Table")
    display_cols = ["strategy"] + metric_cols
    display_cols = [c for c in display_cols if c in df.columns]
    st.dataframe(df[display_cols].round(3), use_container_width=True)


# ────────────────────────────────────────────────────────────────
# D. Training Dashboard
# ────────────────────────────────────────────────────────────────

def training_dashboard_page():
    st.header("📈 Training Dashboard")

    history_path = project_root / "experiments" / "results" / "training_history.json"

    if not history_path.exists():
        st.warning("No training history found. Train the agent first.")
        st.code("python3 experiments/train.py --episodes 5000", language="bash")
        return

    with open(history_path) as f:
        history = json.load(f)

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=("Episode Rewards", "Epsilon Decay",
                        "Evaluation Rewards", "TD Error"),
    )

    # Episode rewards
    rewards = history.get("episode_rewards", [])
    if rewards:
        fig.add_trace(
            go.Scatter(y=rewards, mode="lines", opacity=0.3,
                       name="Raw Reward", line=dict(color="steelblue")),
            row=1, col=1,
        )
        # Moving average
        window = 50
        if len(rewards) >= window:
            ma = np.convolve(rewards, np.ones(window) / window, mode="valid")
            fig.add_trace(
                go.Scatter(
                    x=list(range(window - 1, len(rewards))),
                    y=ma.tolist(),
                    mode="lines",
                    name=f"{window}-ep MA",
                    line=dict(color="darkblue", width=2),
                ),
                row=1, col=1,
            )

    # Epsilon
    epsilons = history.get("epsilons", [])
    if epsilons:
        fig.add_trace(
            go.Scatter(y=epsilons, mode="lines", name="Epsilon",
                       line=dict(color="orange")),
            row=1, col=2,
        )

    # Eval rewards
    eval_rewards = history.get("eval_rewards", [])
    if eval_rewards:
        fig.add_trace(
            go.Scatter(y=eval_rewards, mode="lines+markers",
                       name="Eval Reward", line=dict(color="green")),
            row=2, col=1,
        )

    # TD errors
    td_errors = history.get("td_errors", [])
    if td_errors:
        fig.add_trace(
            go.Scatter(y=td_errors, mode="lines", opacity=0.5,
                       name="TD Error", line=dict(color="red")),
            row=2, col=2,
        )

    fig.update_layout(height=700, showlegend=True, title_text="Q-Learning Training Progress")
    st.plotly_chart(fig, use_container_width=True)

    # Stats
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Episodes", len(rewards))
    col2.metric("Final Epsilon", f"{epsilons[-1]:.4f}" if epsilons else "N/A")
    if rewards:
        col3.metric("Best Reward", f"{max(rewards):.1f}")

    if eval_rewards:
        st.subheader("Evaluation Progress")
        eval_success = history.get("eval_success_rates", [])
        if eval_success:
            eval_df = pd.DataFrame({
                "Checkpoint": range(len(eval_rewards)),
                "Eval Reward": eval_rewards,
                "Success Rate": [f"{s*100:.1f}%" for s in eval_success],
            })
            st.dataframe(eval_df, use_container_width=True)


# ────────────────────────────────────────────────────────────────
# E. Experiment Dashboard
# ────────────────────────────────────────────────────────────────

def experiment_dashboard_page():
    st.header("🧪 Experiment Dashboard")

    results_dir = project_root / "experiments" / "results"

    tabs = st.tabs(["Baseline Comparison", "Capacity Sweep",
                     "Noise Sensitivity", "Reward Sensitivity"])

    with tabs[0]:
        path = results_dir / "baseline_comparison.csv"
        if path.exists():
            df = pd.read_csv(path)
            _display_comparison(df)
        else:
            st.info("Run `python3 experiments/evaluate.py` to generate results.")

    with tabs[1]:
        path = results_dir / "capacity_sweep.csv"
        if path.exists():
            df = pd.read_csv(path)
            st.subheader("Performance vs Memory Capacity")
            _plot_sweep(df, "capacity", "Memory Capacity")
        else:
            st.info("Run `python3 experiments/run_sweeps.py` to generate results.")

    with tabs[2]:
        path = results_dir / "noise_sweep.csv"
        if path.exists():
            df = pd.read_csv(path)
            st.subheader("Performance vs Noise Level")
            _plot_sweep(df, "noise_level", "Noise Level")
        else:
            st.info("Run `python3 experiments/run_sweeps.py` to generate results.")

    with tabs[3]:
        path = results_dir / "reward_sweep.csv"
        if path.exists():
            df = pd.read_csv(path)
            st.subheader("Performance vs Reward Configuration")
            _plot_sweep(df, "reward_config", "Reward Config")
        else:
            st.info("Run `python3 experiments/run_sweeps.py` to generate results.")


def _plot_sweep(df: pd.DataFrame, sweep_col: str, xlabel: str):
    """Plot sweep results."""
    import plotly.express as px

    if "total_reward_mean" in df.columns and sweep_col in df.columns:
        fig = px.line(df, x=sweep_col, y="total_reward_mean",
                      color="strategy", markers=True,
                      title=f"Total Reward vs {xlabel}")
        st.plotly_chart(fig, use_container_width=True)

    if "task_success_rate_mean" in df.columns and sweep_col in df.columns:
        fig = px.line(df, x=sweep_col, y="task_success_rate_mean",
                      color="strategy", markers=True,
                      title=f"Success Rate vs {xlabel}")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Raw Data")
    st.dataframe(df.round(3), use_container_width=True)


if __name__ == "__main__":
    main()
