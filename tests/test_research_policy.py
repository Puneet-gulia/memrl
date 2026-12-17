import random

from memrl.shared_memory.embeddings import HashingEmbedder
from memrl.shared_memory.evaluate import compare_policies
from memrl.shared_memory.research_rl import RLConfig, q_learning_update, reward_for_signal, select_memrl
from memrl.shared_memory.store import SharedMemoryStore


class _ScaleEmbedder:
    name = "reference-scale-test"
    reference_scale = True

    def embed(self, text: str) -> list[float]:
        if "query-marker" in text:
            return [1.0, 0.0]
        return [0.0, 1.0]


def test_q_update_matches_reference_equation():
    cfg = RLConfig()
    new_q, visits, reward_ma = q_learning_update(0.0, -1.0, cfg)
    assert new_q == -0.3
    assert visits == 1
    assert reward_ma == -0.3
    direct, direct_reward = reward_for_signal("useful", cfg)
    indirect, indirect_reward = reward_for_signal("task_success", cfg)
    assert direct == "direct" and direct_reward == 1.0
    assert indirect == "indirect" and indirect_reward == 0.1


def test_epsilon_greedy_uses_score_then_can_explore():
    cfg = RLConfig(epsilon=0.0, topk=1, q_min_threshold=-1.0)
    candidates = [
        {"id": "low", "similarity": 0.50, "q_estimate": 0.0},
        {"id": "high", "similarity": 0.55, "q_estimate": -0.3},
    ]
    greedy = select_memrl(candidates, cfg, random.Random(0), epsilon=0.0)
    assert greedy["selected"][0]["id"] == "low"
    assert greedy["explore"] is False
    explore = select_memrl(candidates, cfg, random.Random(0), epsilon=1.0)
    assert explore["explore"] is True
    assert len(explore["selected"]) == 1


def test_feedback_persists_and_distinguishes_indirect_outcomes(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3", rl_config=RLConfig(epsilon=0.0), rng=random.Random(0))
    root = str(tmp_path / "repo")
    memory = store.record(root, {"type": "decision", "body": "Use a token bucket in the auth middleware.", "agent": "cursor"})
    other = store.record(str(tmp_path / "other"), {"type": "decision", "body": "Use a token bucket in the auth middleware.", "agent": "cursor"})
    direct = store.feedback(root, memory["id"], "useful", "cursor", "this memory answered the task")
    indirect = store.feedback(root, memory["id"], "task_success", "claude", "tests passed")
    assert direct["reliability"] == "direct" and direct["q_value"] == 0.3
    assert indirect["reliability"] == "indirect"
    reloaded = SharedMemoryStore(tmp_path / "memory.sqlite3")
    q_row = reloaded.connection.execute("SELECT q_value, q_visits FROM memory_utility WHERE memory_id=?", (memory["id"],)).fetchone()
    other_row = reloaded.connection.execute("SELECT q_value FROM memory_utility WHERE memory_id=?", (other["id"],)).fetchone()
    assert q_row["q_visits"] == 2
    assert q_row["q_value"] != other_row["q_value"]
    kinds = {row["reliability"] for row in reloaded.connection.execute("SELECT reliability, reward, old_q, new_q FROM learning_episodes")}
    assert {"direct", "indirect"} <= kinds
    assert reloaded.connection.execute("SELECT COUNT(*) AS n FROM shared_memories").fetchone()["n"] == 2


def test_reference_threshold_falls_back_and_local_embedder_does_not(tmp_path, monkeypatch):
    monkeypatch.delenv("MEMRL_SIM_THRESHOLD", raising=False)
    monkeypatch.delenv("MEMRL_POLICY", raising=False)
    root = str(tmp_path / "repo")
    local = SharedMemoryStore(tmp_path / "local.sqlite3", embedder=HashingEmbedder(), rl_config=RLConfig(epsilon=0.0), rng=random.Random(0))
    item = local.record(root, {"type": "decision", "body": "Keep the shared memory database on SQLite WAL.", "agent": "cursor"})
    context = local.context(root, "SQLite WAL database", policy="memrl")
    assert context["policy"] == "memrl"
    assert item["id"] in {row["id"] for row in context["items"]}
    scaled = SharedMemoryStore(tmp_path / "scaled.sqlite3", embedder=_ScaleEmbedder(), rl_config=RLConfig(epsilon=0.0))
    scaled.record(root, {"type": "decision", "body": "unrelated memory body", "agent": "cursor"})
    fallback = scaled.context(root, "query-marker for the task", policy="memrl")
    assert fallback["policy"] == "hybrid-v1"
    assert "fallback" in fallback


def test_test_outcome_does_not_apply_full_environment_reward(tmp_path):
    store = SharedMemoryStore(tmp_path / "memory.sqlite3", rl_config=RLConfig(epsilon=0.0), rng=random.Random(0))
    root = str(tmp_path / "repo")
    memory = store.record(root, {"type": "decision", "body": "Run the memory tests before accepting the policy.", "agent": "cursor"})
    store.context(root, "memory tests", policy="memrl", session_id="s1")
    store.event(root, {"session_id": "s1", "kind": "postToolUse", "agent": "codex", "payload": {"tool_name": "Bash", "tool_input": {"command": "pytest -q"}, "tool_response": "3 passed"}})
    row = store.connection.execute(
        "SELECT reliability, reward, new_q FROM learning_episodes WHERE memory_id=? AND signal='task_success'",
        (memory["id"],),
    ).fetchone()
    assert row["reliability"] == "indirect"
    assert row["reward"] == 0.1
    assert row["new_q"] == 0.03
    count = store.connection.execute("SELECT COUNT(*) AS n FROM shared_memories").fetchone()["n"]
    store.apply_environment_outcome(root, [memory["id"]], True)
    assert store.connection.execute("SELECT COUNT(*) AS n FROM shared_memories").fetchone()["n"] == count


def test_policy_probe_keeps_held_out_tasks_disjoint():
    report = compare_policies()
    assert set(report["train_ids"]).isdisjoint(report["heldout_ids"])
    memrl = report["policies"]["memrl"]["heldout"]["success_rate"]
    for policy in ("fifo", "lru", "hybrid-v1"):
        assert memrl > report["policies"][policy]["heldout"]["success_rate"]
    assert report["policies"]["memrl"]["q"]["gold"] > report["policies"]["memrl"]["q"]["distractor"]
