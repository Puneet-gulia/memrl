"""Development-seed grid for FIFO, LRU, LFU, and unlimited capacity.

Seeds are ``0–99`` only. Test seeds ``50000–50029`` are refused.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memrl_v2.config import RunConfig
from memrl_v2.stream import generate_episode
from memrl_v3.config import (
    CAPACITIES,
    DEV_SEEDS,
    MEANINGFUL_GAP,
    OPERATING_K,
    POLICIES,
    RETRIEVAL_LIMITS,
)
from memrl_v3.env import run_episode
from memrl_v2.config import SUITES

RESULTS = ROOT / "experiments" / "v3" / "results"
FORBIDDEN = range(50000, 50030)


def _seeds() -> list[int]:
    seeds = list(DEV_SEEDS)
    leaked = [seed for seed in seeds if seed in FORBIDDEN]
    if leaked or min(seeds) < 0 or max(seeds) > 99:
        raise RuntimeError(f"development evaluation refused seeds {seeds[:8]}")
    return seeds


def _mean(rows: list[dict], field: str) -> float:
    return sum(row[field] for row in rows) / len(rows)


def select_capacity(summary: dict[tuple[str, int, int], dict[str, float]]) -> int:
    """Smallest C whose FIFO success at K=2 is still at least 0.05 below unlimited.

    The gap is the unweighted mean of the four suite gaps.
    """
    eligible: list[int] = []
    for capacity in CAPACITIES:
        gaps = []
        for suite in SUITES:
            fifo = summary[("fifo", capacity, OPERATING_K)][suite]
            ceiling = summary[("unlimited", None, OPERATING_K)][suite]
            gaps.append(ceiling - fifo)
        if sum(gaps) / len(gaps) >= MEANINGFUL_GAP:
            eligible.append(capacity)
    if not eligible:
        raise RuntimeError("FIFO is within 0.05 of unlimited at every capacity")
    return min(eligible)


def main() -> None:
    seeds = _seeds()
    cfg = RunConfig()
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for suite in SUITES:
        for seed in seeds:
            episode = generate_episode(cfg, seed, suite)
            for policy in POLICIES:
                capacities = (None,) if policy == "unlimited" else CAPACITIES
                for capacity in capacities:
                    for limit in RETRIEVAL_LIMITS:
                        result = run_episode(episode, policy, capacity, limit)
                        rows.append(
                            {
                                "suite": suite,
                                "seed": seed,
                                "policy": policy,
                                "capacity": -1 if capacity is None else capacity,
                                "K": limit,
                                "success_rate": result.success_rate,
                                "absent_rate": result.absent_rate,
                                "retrieval_rate": result.retrieval_rate,
                                "queries": result.queries,
                                "hits": result.hits,
                                "absent": result.absent,
                                "retrieval": result.retrieval,
                                "peak_occupancy": result.peak_occupancy,
                                "ungrounded": result.ungrounded,
                            }
                        )
    csv_path = RESULTS / "dev_grid.csv"
    header = list(rows[0].keys())
    lines = [",".join(header)]
    for row in rows:
        lines.append(",".join(str(row[column]) for column in header))
    csv_path.write_text("\n".join(lines) + "\n")

    grouped: dict[tuple[str, int | None, int, str], list[dict]] = defaultdict(list)
    for row in rows:
        capacity = None if row["capacity"] == -1 else int(row["capacity"])
        grouped[(row["policy"], capacity, int(row["K"]), row["suite"])].append(row)

    summary: dict[tuple[str, int | None, int], dict[str, float]] = {}
    tables: list[dict] = []
    for (policy, capacity, limit, suite), group in sorted(
        grouped.items(),
        key=lambda item: (
            item[0][0],
            -1 if item[0][1] is None else item[0][1],
            item[0][2],
            item[0][3],
        ),
    ):
        cell = {
            "policy": policy,
            "capacity": capacity,
            "K": limit,
            "suite": suite,
            "success_rate": _mean(group, "success_rate"),
            "absent_rate": _mean(group, "absent_rate"),
            "retrieval_rate": _mean(group, "retrieval_rate"),
            "ungrounded": _mean(group, "ungrounded"),
            "episodes": len(group),
        }
        tables.append(cell)
        summary.setdefault((policy, capacity, limit), {})[suite] = cell["success_rate"]

    chosen_c = select_capacity(summary)
    config = {
        "seeds": [seeds[0], seeds[-1]],
        "n_seeds": len(seeds),
        "suites": list(SUITES),
        "capacities": list(CAPACITIES),
        "retrieval_limits": list(RETRIEVAL_LIMITS),
        "policies": list(POLICIES),
        "generator": {
            "max_steps": cfg.max_steps,
            "fact_probability": cfg.fact_probability,
            "noise_level": cfg.noise_level,
            "topic_skew": cfg.topic_skew,
            "kind_flip_prob": cfg.kind_flip_prob,
        },
        "operating_K": OPERATING_K,
        "operating_C": chosen_c,
        "meaningful_gap": MEANINGFUL_GAP,
        "test_seeds_used": False,
    }
    (RESULTS / "dev_config.json").write_text(json.dumps(config, indent=2) + "\n")
    (RESULTS / "dev_summary.json").write_text(json.dumps(tables, indent=2) + "\n")
    print(json.dumps(config, indent=2))
    print(f"wrote {csv_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
