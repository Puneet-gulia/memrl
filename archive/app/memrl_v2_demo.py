"""MemRL 2.0 demo.

A local Streamlit page for the trained memory managers. It steps the same
``MemoryEnv``, bank, temporal checker, and frozen ranker used in evaluation.
It does not call Ollama or any other language-model API.

Launch from the repository root:

    streamlit run app/memrl_v2_demo.py

``python app/memrl_v2_demo.py --check`` loads every selectable policy and
steps one fact and one query on each suite.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memrl_v2.baselines import get_policy
from memrl_v2.config import SUITES, RunConfig
from memrl_v2.env import MemoryEnv
from memrl_v2.ppo import PPOAgent
from memrl_v2.ranker import RetrievalRanker, checkpoint_sha
from memrl_v2.schema import (
    ATTRIBUTES,
    KINDS,
    VALUES,
    FactEvent,
    Query,
    QueryEvent,
    Record,
    answers,
)
from memrl_v2.stream import generate_episode
from memrl_v2.utility import UtilityEstimator

POLICY_LABELS = (
    ("ppo_utility", "PPO with utility features"),
    ("ppo_plain", "PPO without utility features"),
    ("fifo", "FIFO"),
    ("lru", "LRU"),
    ("lfu", "LFU"),
    ("greedy", "Greedy utility"),
)


@dataclass
class Runtime:
    cfg: RunConfig
    ranker: RetrievalRanker
    utility: UtilityEstimator | None
    ppo_utility: PPOAgent | None
    ppo_plain: PPOAgent | None
    ranker_sha: str
    notes: list[str]


def load_runtime(root: Path | None = None) -> Runtime:
    """Load the frozen ranker, utility estimator, and PPO checkpoints once."""
    root = ROOT if root is None else Path(root)
    cfg = RunConfig()
    cfg.ranker_path = str(root / cfg.ranker_path)
    cfg.utility_path = str(root / cfg.utility_path)
    cfg.ppo_utility_path = str(root / cfg.ppo_utility_path)
    cfg.ppo_plain_path = str(root / cfg.ppo_plain_path)
    notes: list[str] = []
    ranker_file = Path(cfg.ranker_path)
    if not ranker_file.exists():
        raise FileNotFoundError(
            f"Missing ranker checkpoint at {cfg.ranker_path}. "
            "Fit it with experiments/v2/fit_ranker.py before opening the demo."
        )
    ranker = RetrievalRanker.load(cfg.ranker_path, cfg)
    utility = None
    utility_file = Path(cfg.utility_path)
    if utility_file.exists():
        utility = UtilityEstimator.load(cfg.utility_path, cfg)
    else:
        notes.append(
            "Utility checkpoint is missing, so PPO with utility features and "
            "greedy utility are unavailable."
        )
    ppo_utility = None
    ppo_plain = None
    if Path(cfg.ppo_utility_path).exists() and utility is not None:
        ppo_utility = PPOAgent.load(cfg.ppo_utility_path, cfg, utility)
        if ppo_utility.item_dim != 21:
            notes.append(
                f"PPO with utility loaded with item width {ppo_utility.item_dim}, expected 21."
            )
    elif not Path(cfg.ppo_utility_path).exists():
        notes.append("PPO with utility features is not available (checkpoint missing).")
    if Path(cfg.ppo_plain_path).exists():
        ppo_plain = PPOAgent.load(cfg.ppo_plain_path, cfg, None)
        if ppo_plain.item_dim != 19:
            notes.append(
                f"PPO without utility loaded with item width {ppo_plain.item_dim}, expected 19."
            )
    else:
        notes.append("PPO without utility features is not available (checkpoint missing).")
    return Runtime(
        cfg=cfg,
        ranker=ranker,
        utility=utility,
        ppo_utility=ppo_utility,
        ppo_plain=ppo_plain,
        ranker_sha=checkpoint_sha(cfg.ranker_path),
        notes=notes,
    )


def available_policies(runtime: Runtime) -> list[tuple[str, str]]:
    ready = []
    for key, label in POLICY_LABELS:
        if key == "ppo_utility" and runtime.ppo_utility is None:
            continue
        if key == "ppo_plain" and runtime.ppo_plain is None:
            continue
        if key == "greedy" and runtime.utility is None:
            continue
        ready.append((key, label))
    return ready


def make_policy(runtime: Runtime, name: str, seed: int):
    """A callable the environment can use. PPO actions come from the checkpoint."""
    if name == "ppo_utility":
        if runtime.ppo_utility is None:
            raise FileNotFoundError("PPO with utility features is not loaded.")
        agent = runtime.ppo_utility

        def _utility_policy(observation, _agent=agent):
            action, _logp, _value, _entropy = _agent.act(observation, deterministic=True)
            return action

        return _utility_policy
    if name == "ppo_plain":
        if runtime.ppo_plain is None:
            raise FileNotFoundError("PPO without utility features is not loaded.")
        agent = runtime.ppo_plain

        def _plain_policy(observation, _agent=agent):
            action, _logp, _value, _entropy = _agent.act(observation, deterministic=True)
            return action

        return _plain_policy
    if name == "greedy" and runtime.utility is None:
        raise FileNotFoundError("Greedy utility needs the utility checkpoint.")
    return get_policy(name, runtime.cfg, seed, utility=runtime.utility)


def describe_record(record: Record | None) -> str:
    if record is None:
        return "—"
    return (
        f"#{record.record_id} {record.attribute} = {record.value} "
        f"({record.kind}, from t={record.t_from})"
    )


def _catalog(env: MemoryEnv) -> dict[int, Record]:
    assert env.episode is not None
    return {record.record_id: record for record in env.episode.records}


def take_step(env: MemoryEnv, policy) -> dict:
    """Advance one generated or submitted event and describe the decision."""
    if env.episode is None:
        raise RuntimeError("Start an episode before stepping.")
    if env.pos >= len(env.episode.events):
        return {"kind": "finished", "text": "This episode has no further events."}
    observation = env._observe()
    event = env.episode.events[env.pos]
    catalog = _catalog(env)
    if isinstance(event, FactEvent):
        record = catalog[event.record_id]
        action = int(policy(observation))
        occupied_before = {
            index: slot.record_id
            for index, slot in enumerate(env.bank.slots)
            if slot.occupied
        }
        _obs, reward, done, info = env.step(action)
        if action == 0:
            decision = "Ignored this fact."
            detail = describe_record(record)
        else:
            slot = action - 1
            previous = occupied_before.get(slot)
            if previous is None:
                decision = f"Wrote the fact into empty slot {slot}."
            else:
                decision = (
                    f"Replaced slot {slot}, which held #{previous}, "
                    f"with this fact."
                )
            detail = describe_record(record)
        return {
            "kind": "fact",
            "t": event.t,
            "decision": decision,
            "detail": detail,
            "reward": reward,
            "done": done,
            "occupancy": info["occupancy"],
            "action": action,
        }
    query = event.query
    _obs, reward, done, info = env.step(None)
    needed = answers(query, env.episode.records)
    retrieved = [
        catalog[record_id] for record_id in info["retrieved_ids"] if record_id in catalog
    ]
    gold = [catalog[record_id] for record_id in sorted(needed) if record_id in catalog]
    return {
        "kind": "query",
        "t": event.t,
        "query_kind": query.kind,
        "attribute": query.attribute,
        "t_ref": query.t_ref,
        "correct": bool(info["correct"]),
        "reward": reward,
        "done": done,
        "retrieved": retrieved,
        "gold": gold,
        "needed_ids": sorted(needed),
        "retrieved_ids": list(info["retrieved_ids"]),
        "stale": bool(info["stale"]),
        "occupancy": info["occupancy"],
    }


def submit_fact(env: MemoryEnv, attribute: str, value: str, kind: str) -> None:
    """Insert a structured fact as the next event. The same checker will score it."""
    if env.episode is None:
        raise RuntimeError("Start an episode first.")
    if attribute not in VALUES or value not in VALUES[attribute]:
        raise ValueError("Choose an attribute and one of its known values.")
    next_id = max((record.record_id for record in env.episode.records), default=0) + 1
    t = _next_time(env)
    record = Record(
        record_id=next_id,
        entity="user",
        attribute=attribute,
        value=value,
        kind=kind,
        t_from=t,
        t_to=env.cfg.max_steps + 10_000,
        noisy_importance=0.4,
        supersedes=None,
        text=f"The user's {attribute} is {value}.",
    )
    env.episode.records.append(record)
    env.episode.events.insert(env.pos, FactEvent(t=t, record_id=next_id))


def submit_query(env: MemoryEnv, kind: str, attribute: str, t_ref: int | None) -> None:
    if env.episode is None:
        raise RuntimeError("Start an episode first.")
    if kind not in ("current", "historical", "change"):
        raise ValueError(kind)
    next_id = max(
        (
            event.query.query_id
            for event in env.episode.events
            if isinstance(event, QueryEvent)
        ),
        default=0,
    ) + 1
    t = _next_time(env)
    env.episode.events.insert(
        env.pos,
        QueryEvent(t=t, query=Query(next_id, kind, "user", attribute, t, t_ref)),
    )


def _next_time(env: MemoryEnv) -> int:
    assert env.episode is not None
    if env.pos < len(env.episode.events):
        return int(env.episode.events[env.pos].t)
    if env.episode.events:
        return int(env.episode.events[-1].t) + 1
    return 0


def self_check() -> None:
    """Load every selectable policy and step each suite far enough to see both event types."""
    runtime = load_runtime(ROOT)
    policies = available_policies(runtime)
    names = [key for key, _label in policies]
    expected = [key for key, _label in POLICY_LABELS]
    missing = [key for key in expected if key not in names]
    if missing:
        raise SystemExit(f"policies unavailable: {missing}. Notes: {runtime.notes}")
    if runtime.ppo_utility is None or runtime.ppo_plain is None:
        raise SystemExit("both PPO checkpoints must load")
    if runtime.ppo_utility.item_dim != 21 or runtime.ppo_plain.item_dim != 19:
        raise SystemExit(
            f"observation widths {runtime.ppo_utility.item_dim}, {runtime.ppo_plain.item_dim}"
        )
    env = MemoryEnv(runtime.cfg, runtime.ranker)
    if env.ranker is not runtime.ranker:
        raise SystemExit("demo environment did not keep the shared ranker")
    for key, _label in policies:
        for suite in SUITES:
            episode = generate_episode(runtime.cfg, 0, suite)
            observation = env.reset_episode(episode)
            if observation.step_type not in ("fact", "query"):
                raise SystemExit(f"{suite} produced no event")
            policy = make_policy(runtime, key, 0)
            seen = set()
            for _ in range(40):
                result = take_step(env, policy)
                seen.add(result["kind"])
                if result["kind"] == "fact" and not 0 <= result["action"] <= runtime.cfg.memory_capacity:
                    raise SystemExit(f"{key} returned action {result['action']}")
                if result["kind"] == "query" and result["reward"] not in (0.0, 1.0):
                    raise SystemExit("query reward left the checker")
                if "fact" in seen and "query" in seen:
                    break
            if seen.isdisjoint({"fact", "query"}):
                raise SystemExit(f"{key} on {suite} did not step")
    print(
        f"demo check ok policies={names} ranker={runtime.ranker_sha} "
        f"dims={runtime.ppo_utility.item_dim},{runtime.ppo_plain.item_dim}"
    )


def main() -> None:
    import pandas as pd
    import streamlit as st

    st.set_page_config(page_title="MemRL 2.0 demo", page_icon="🧠", layout="wide")
    st.title("MemRL 2.0 memory manager")
    st.caption("Local demo of the trained policies. No language-model call is made.")

    try:
        runtime = _cached_runtime()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    for note in runtime.notes:
        st.warning(note)
    choices = available_policies(runtime)
    if not choices:
        st.error("No policies could be loaded. Check the checkpoints under experiments/v2/results/.")
        st.stop()

    with st.sidebar:
        st.header("Episode")
        st.markdown(
            "When a fact arrives, the policy either ignores it or writes it into "
            "one of 8 slots. A write into an occupied slot replaces that record. "
            "When a query arrives, the frozen ranker returns at most 2 stored "
            "records. The query succeeds only if those records answer it. "
            "A change-detection query succeeds only when both the old value and "
            "the new value are retrieved."
        )
        label_by_key = dict(choices)
        policy_name = st.selectbox(
            "Memory policy",
            options=[key for key, _label in choices],
            format_func=lambda key: label_by_key[key],
        )
        suite = st.selectbox("Evaluation suite", options=list(SUITES))
        seed = st.number_input("Episode seed", min_value=0, max_value=100_000, value=0, step=1)
        st.caption(
            f"Shared ranker `{runtime.ranker_sha}`. "
            "Seeds 0–2 are the development slice. Seeds 50000–50029 are the held-out table."
        )
        if st.button("New episode", type="primary"):
            st.session_state.demo_token = None

    token = (policy_name, suite, int(seed))
    if st.session_state.get("demo_token") != token:
        _start_episode(runtime, policy_name, suite, int(seed))
        st.session_state.demo_token = token

    env: MemoryEnv = st.session_state.demo_env
    if env.ranker is not runtime.ranker:
        st.error("The episode is not using the shared ranker. Start a new episode.")
        st.stop()

    if st.button("Next event"):
        _advance(env, st.session_state.demo_policy)

    hits = st.session_state.demo_hits
    queries = st.session_state.demo_queries
    occupancy = env.bank.occupancy()
    left, middle, right = st.columns(3)
    left.metric("Occupancy", f"{occupancy} / {runtime.cfg.memory_capacity}")
    middle.metric("Queries answered", f"{hits} / {queries}" if queries else "0 / 0")
    success = (hits / queries) if queries else 0.0
    right.metric("Success so far", f"{success:.0%}")
    st.info(_pending_text(env))

    fact_tab, query_tab = st.tabs(["Submit a fact", "Submit a query"])
    with fact_tab:
        attribute = st.selectbox("Attribute", options=list(ATTRIBUTES), key="fact_attr")
        with st.form("fact_form"):
            value = st.selectbox("Value", options=list(VALUES[attribute]))
            kind = st.selectbox("Kind", options=list(KINDS), index=list(KINDS).index("stable"))
            if st.form_submit_button("Queue this fact"):
                try:
                    submit_fact(env, attribute, value, kind)
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    st.rerun()
    with query_tab:
        query_kind = st.selectbox(
            "Query type",
            options=("current", "historical", "change"),
            format_func=lambda kind: {
                "current": "Current value",
                "historical": "Historical value",
                "change": "Change detection (both endpoints)",
            }[kind],
        )
        query_attribute = st.selectbox("Attribute", options=list(ATTRIBUTES), key="query_attr")
        with st.form("query_form"):
            t_ref = st.number_input(
                "Historical reference time (used only for historical queries)",
                min_value=0,
                value=0,
                step=1,
            )
            if st.form_submit_button("Queue this query"):
                submit_query(
                    env,
                    query_kind,
                    query_attribute,
                    int(t_ref) if query_kind == "historical" else None,
                )
                st.rerun()

    st.subheader("Memory bank")
    bank_rows = []
    catalog = _catalog(env)
    for index, slot in enumerate(env.bank.slots):
        if not slot.occupied:
            bank_rows.append(
                {"Slot": index, "Status": "empty", "Record": "—", "Usage": 0, "Last access": "—"}
            )
            continue
        record = catalog.get(slot.record_id)
        bank_rows.append(
            {
                "Slot": index,
                "Status": "occupied",
                "Record": describe_record(record) if record else f"#{slot.record_id}",
                "Usage": int(slot.usage),
                "Last access": str(slot.last_accessed),
            }
        )
    st.dataframe(pd.DataFrame(bank_rows), width="stretch", hide_index=True)

    st.subheader("Decisions")
    if not st.session_state.demo_log:
        st.write("Step the episode to see writes, replacements, ignores, and query results.")
    else:
        st.dataframe(
            pd.DataFrame(st.session_state.demo_log),
            width="stretch",
            hide_index=True,
        )


def _cached_runtime() -> Runtime:
    import streamlit as st

    return st.session_state.setdefault("memrl_v2_runtime", load_runtime(ROOT))


def _start_episode(runtime: Runtime, policy_name: str, suite: str, seed: int) -> None:
    import streamlit as st

    episode = generate_episode(runtime.cfg, seed, suite)
    env = MemoryEnv(runtime.cfg, runtime.ranker)
    env.reset_episode(episode)
    st.session_state.demo_env = env
    st.session_state.demo_policy = make_policy(runtime, policy_name, seed)
    st.session_state.demo_log = []
    st.session_state.demo_hits = 0
    st.session_state.demo_queries = 0


def _advance(env: MemoryEnv, policy) -> None:
    import streamlit as st

    result = take_step(env, policy)
    if result["kind"] == "finished":
        st.session_state.demo_log.append(
            {"Time": "—", "Event": "End", "What happened": result["text"], "Outcome": "—"}
        )
        return
    if result["kind"] == "fact":
        st.session_state.demo_log.append(
            {
                "Time": result["t"],
                "Event": "Fact",
                "What happened": f"{result['decision']} {result['detail']}",
                "Outcome": "Reward 0 (facts are scored later, by queries)",
            }
        )
        return
    st.session_state.demo_queries += 1
    st.session_state.demo_hits += int(result["correct"])
    retrieved = ", ".join(describe_record(record) for record in result["retrieved"]) or "nothing"
    gold = ", ".join(describe_record(record) for record in result["gold"]) or "no gold record"
    if result["query_kind"] == "change":
        endpoint_bits = []
        for record in result["gold"]:
            mark = "retrieved" if record.record_id in result["retrieved_ids"] else "missing"
            endpoint_bits.append(f"{describe_record(record)} [{mark}]")
        change_text = (
            " Change detection needs both endpoints: " + "; ".join(endpoint_bits) + "."
        )
    else:
        change_text = ""
    outcome = "Success" if result["correct"] else "Failure"
    if result["stale"]:
        outcome += " (retrieved a superseded value)"
    label = {
        "current": "Current-value query",
        "historical": "Historical query",
        "change": "Change-detection query",
    }[result["query_kind"]]
    st.session_state.demo_log.append(
        {
            "Time": result["t"],
            "Event": label,
            "What happened": f"Retrieved {retrieved}. Gold: {gold}.{change_text}",
            "Outcome": outcome,
        }
    )


def _pending_text(env: MemoryEnv) -> str:
    if env.episode is None or env.pos >= len(env.episode.events):
        return "The generated stream is finished. Queue a fact or a query, or start a new episode."
    event = env.episode.events[env.pos]
    catalog = _catalog(env)
    if isinstance(event, FactEvent):
        return f"Next event at t={event.t}: fact. {describe_record(catalog.get(event.record_id))}."
    query = event.query
    extra = f", reference time {query.t_ref}" if query.t_ref is not None else ""
    return (
        f"Next event at t={event.t}: {query.kind} query about {query.attribute}{extra}."
    )


if __name__ == "__main__":
    if "--check" in sys.argv:
        self_check()
    else:
        main()
