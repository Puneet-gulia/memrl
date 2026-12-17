"""Compare trained Double DQN agents with FIFO, LRU, and LFU at C=4, K=2.

Development seeds 0–99 are held out from training. Test seeds are refused.
Phase 1.1 summary files are read and not rewritten.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from memrl_v2.config import SUITES, RunConfig
from memrl_v2.stream import generate_episode
from memrl_v3.dqn import DoubleDQN, Greedy
from memrl_v3.rollout import rollout

CAPACITY = 4
LIMIT = 2
HORIZON = 200

RESULTS = ROOT / "experiments" / "v3" / "results"
PHASE2 = RESULTS / "phase2"
DEV = list(range(0, 100))
FORBIDDEN = range(50000, 50030)


def _load(path: Path) -> DoubleDQN:
    agent = DoubleDQN(seed=0)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    agent.online.load_state_dict(payload["online"])
    agent.target.load_state_dict(payload["target"])
    agent.online.eval()
    return agent


def _mean(rows: list[dict], key: str) -> float:
    return sum(row[key] for row in rows) / len(rows)


def main() -> None:
    for seed in DEV:
        if seed in FORBIDDEN:
            raise RuntimeError(f"refusing test seed {seed}")
    summary = json.loads((RESULTS / "dev_summary.json").read_text())
    baselines = []
    for policy in ("fifo", "lru", "lfu"):
        for suite in SUITES:
            cell = next(
                row
                for row in summary
                if row["policy"] == policy
                and row["capacity"] == CAPACITY
                and row["K"] == LIMIT
                and row["suite"] == suite
            )
            baselines.append(
                {
                    "policy": policy,
                    "suite": suite,
                    "success_rate": cell["success_rate"],
                    "absent_rate": cell["absent_rate"],
                    "retrieval_rate": cell["retrieval_rate"],
                }
            )
    agents = sorted((PHASE2).glob("seed_*/model.pt"))
    if not agents:
        raise RuntimeError("no trained model.pt under experiments/v3/results/phase2")
    agent_rows: list[dict] = []
    trace_choice = None
    for model_path in agents:
        agent = _load(model_path)
        frozen = Greedy(agent)
        seed_name = model_path.parent.name
        for suite in SUITES:
            for seed in DEV:
                episode = generate_episode(RunConfig(), seed, suite)
                stats, _, _ = rollout(
                    episode,
                    frozen,
                    capacity=CAPACITY,
                    limit=LIMIT,
                    horizon=HORIZON,
                    explore=False,
                )
                agent_rows.append(
                    {
                        "policy": "double_dqn",
                        "agent": seed_name,
                        "suite": suite,
                        "seed": seed,
                        "success_rate": stats.success_rate,
                        "absent_rate": stats.absent_rate,
                        "retrieval_rate": stats.retrieval_rate,
                        "admits": stats.admits,
                        "rejects": stats.rejects,
                        "replacements": stats.replacements,
                        "readmissions": stats.readmissions,
                        "readmission_accepts": stats.readmission_accepts,
                        "decisions": stats.decisions,
                    }
                )
                accepted = stats.readmission_accepts > 0
                offered = stats.readmissions > 0
                if trace_choice is None and offered:
                    trace_choice = (model_path, suite, seed, accepted)
                elif trace_choice is not None and accepted and not trace_choice[3]:
                    trace_choice = (model_path, suite, seed, accepted)
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in agent_rows:
        grouped[(row["agent"], row["suite"])].append(row)
    by_suite = []
    for (agent_name, suite), rows in sorted(grouped.items()):
        by_suite.append(
            {
                "policy": "double_dqn",
                "agent": agent_name,
                "suite": suite,
                "success_rate": _mean(rows, "success_rate"),
                "absent_rate": _mean(rows, "absent_rate"),
                "retrieval_rate": _mean(rows, "retrieval_rate"),
                "reject_share": _mean(rows, "rejects") / max(_mean(rows, "decisions"), 1e-9),
                "admit_share": _mean(rows, "admits") / max(_mean(rows, "decisions"), 1e-9),
                "replace_share": _mean(rows, "replacements") / max(_mean(rows, "decisions"), 1e-9),
                "readmission_offers": _mean(rows, "readmissions"),
                "readmission_accepts": _mean(rows, "readmission_accepts"),
            }
        )
    payload = {
        "seeds": [0, 99],
        "capacity": CAPACITY,
        "K": LIMIT,
        "test_seeds_used": False,
        "baselines_source": "experiments/v3/results/dev_summary.json",
        "baselines": baselines,
        "double_dqn": by_suite,
    }
    (PHASE2 / "comparison.json").write_text(json.dumps(payload, indent=2) + "\n")
    if trace_choice is not None:
        _write_trace(*trace_choice[:3])
    print(json.dumps({"agents": len(agents), "rows": len(agent_rows), "trace": trace_choice is not None}, indent=2))


def _write_trace(model_path: Path, suite: str, seed: int) -> None:
    agent = _load(model_path)
    episode = generate_episode(RunConfig(), seed, suite)
    _, _, views = rollout(
        episode,
        Greedy(agent),
        capacity=CAPACITY,
        limit=LIMIT,
        horizon=HORIZON,
        explore=False,
        trace=True,
    )
    full = [
        view
        for view in views
        if view.readmission and all(not label.startswith("admit") for label in view.labels)
    ]
    chosen = full[0] if full else next((view for view in views if view.readmission), views[0])
    # Include the readmission decision and the query results that follow it
    # are already inside the training checker. Re-score is not required.
    text = _render(model_path.parent.name, suite, seed, chosen, views)
    (PHASE2 / "trace.md").write_text(text)
    (PHASE2 / "trace.json").write_text(
        json.dumps(
            {
                "agent": model_path.parent.name,
                "suite": suite,
                "seed": seed,
                "decision": chosen.__dict__,
            },
            indent=2,
        )
        + "\n"
    )


def _render(agent: str, suite: str, seed: int, view, views: list) -> str:
    lines = [
        f"# Admission trace",
        "",
        f"Agent `{agent}`, suite `{suite}`, generator seed `{seed}`, C=4, K=2, greedy.",
        "",
        "The bank below is the memory **before** the action. The candidate is not yet a resident.",
        "",
        "## Bank",
        "",
    ]
    if not view.bank:
        lines.append("Empty.")
    else:
        for row in view.bank:
            state = "open" if row["open"] else "closed"
            lines.append(
                f"- version {row['version_id']}: {row['attribute']}={row['value']}, "
                f"t_from={row['t_from']}, {state}, usage={row['usage']}, "
                f"confirmations={row['confirmations']}, admitted_at={row['admitted_at']}"
            )
    lines.extend(
        [
            "",
            "## Candidate",
            "",
            f"- version {view.candidate_id}: {view.attribute}={view.value}",
            f"- original t_from={view.t_from}, open={view.open}, confirmations={view.confirmations}",
            f"- readmission of an evicted version: {view.readmission}",
            "",
            "## Q-values",
            "",
        ]
    )
    for label, value in zip(view.labels, view.q_values or []):
        mark = " ← selected" if label == view.chosen else ""
        lines.append(f"- `{label}`: {value:.4f}{mark}")
    victim = "none" if view.victim_id is None else str(view.victim_id)
    lines.extend(
        [
            "",
            f"Selected `{view.chosen}` at t={view.t}. Evicted version: {victim}.",
            "",
            "Reject is always legal. A free seat is a different action from replacing a resident. "
            "The same network scored every row; the victim features are the only part that changes.",
            "",
            f"This episode contained {sum(1 for item in views if item.readmission)} readmission decision(s).",
            "",
            "## Queries before the next decision",
            "",
        ]
    )
    if not view.following:
        lines.append("No query arrived before the next admission decision or the end of the episode.")
    else:
        for query in view.following:
            lines.append(
                f"- t={query['t']} {query['kind']} {query['attribute']}: {query['outcome']}"
            )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
