"""Phase 2.1 diagnosis. Reads saved logs and weights. Does not train or overwrite them."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from memrl_v2.config import SUITES, RunConfig
from memrl_v2.schema import ATTRIBUTES, VALUES, FactEvent, QueryEvent
from memrl_v2.stream import generate_episode
from memrl_v3.baselines import victim
from memrl_v3.dqn import DoubleDQN, Greedy
from memrl_v3.features import (
    CANDIDATE_DIM,
    FEATURE_DIM,
    VERSION_DIM,
    VICTIM_DIM,
    QueryMix,
    build_actions,
    stable_hash_bits,
)
from memrl_v3.retrieve import classify, required_versions, retrieve
from memrl_v3.rollout import rollout
from memrl_v3.store import TemporalStore
from memrl_v3.world import WorldLog
from experiments.v3.evaluate_agent import _load

PHASE2 = ROOT / "experiments" / "v3" / "results" / "phase2"
OUT = PHASE2 / "diagnosis"
DEV = range(100)


def _smooth(values: list[float], window: int) -> list[float]:
    out = []
    for index in range(len(values)):
        start = max(0, index - window + 1)
        chunk = values[start : index + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def learning_curves() -> dict:
    report = {}
    for seed in (0, 1, 2):
        rows = [
            json.loads(line)
            for line in (PHASE2 / f"seed_{seed}" / "episodes.jsonl").read_text().splitlines()
        ]
        success = [row["success_rate"] for row in rows]
        loss = [row["loss"] for row in rows]
        mean_q = [row["mean_q"] for row in rows]
        val = [(row["episode"], row["val_success"]) for row in rows if row["val_success"] is not None]
        by_suite: dict[str, dict[str, float]] = {}
        for suite in SUITES:
            group = [row for row in rows if row["suite"] == suite]
            decisions = sum(row["decisions"] for row in group)
            by_suite[suite] = {
                "episodes": len(group),
                "mean_train_success": sum(row["success_rate"] for row in group) / len(group),
                "reject_share": sum(row["rejects"] for row in group) / decisions,
                "admit_share": sum(row["admits"] for row in group) / decisions,
                "replace_share": sum(row["replacements"] for row in group) / decisions,
                "readmission_offers": sum(row["readmissions"] for row in group) / len(group),
                "readmission_accept_rate": (
                    sum(row["readmission_accepts"] for row in group)
                    / max(sum(row["readmissions"] for row in group), 1)
                ),
                "mean_critical_retention": _mean_present(
                    row["critical_retention"] for row in group
                ),
            }
        early = success[:100]
        late = success[-100:]
        report[f"seed_{seed}"] = {
            "episodes": len(rows),
            "train_success_first_100": sum(early) / len(early),
            "train_success_last_100": sum(late) / len(late),
            "smoothed_success_at": {
                "0": _smooth(success, 50)[0],
                "250": _smooth(success, 50)[250],
                "500": _smooth(success, 50)[500],
                "750": _smooth(success, 50)[750],
                "999": _smooth(success, 50)[999],
            },
            "val_success": [{"episode": episode, "success": value} for episode, value in val],
            "loss_first_after_warmup": next(row["loss"] for row in rows if row["loss"] > 0),
            "loss_last_100": sum(loss[-100:]) / 100,
            "mean_q_last_100": sum(mean_q[-100:]) / 100,
            "std_of_episode_mean_q_last_100": float(np.std(mean_q[-100:])),
            "epsilon_last": rows[-1]["epsilon"],
            "suites": by_suite,
            "curve_success_every_50": [
                sum(success[index : index + 50]) / 50 for index in range(0, 1000, 50)
            ],
            "curve_loss_every_50": [
                sum(loss[index : index + 50]) / 50 for index in range(0, 1000, 50)
            ],
            "curve_q_every_50": [
                sum(mean_q[index : index + 50]) / 50 for index in range(0, 1000, 50)
            ],
        }
    return report


def _mean_present(values) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return sum(present) / len(present)


def hash_audit() -> dict:
    codes: dict[tuple[int, ...], list[str]] = defaultdict(list)
    for attribute, values in VALUES.items():
        for value in values:
            bits = tuple(int(bit) for bit in stable_hash_bits(f"{attribute}:{value}"))
            codes[bits].append(f"{attribute}:{value}")
    noise_codes: dict[tuple[int, ...], int] = defaultdict(int)
    noise_count = 0
    for suite in SUITES:
        for seed in range(20):
            episode = generate_episode(RunConfig(), seed, suite)
            for record in episode.records:
                if record.kind != "noise":
                    continue
                noise_count += 1
                bits = tuple(
                    int(bit) for bit in stable_hash_bits(f"noise:{record.record_id}:{record.value}")
                )
                # The feature hashes attribute:value, and noise attributes are unique.
                from memrl_v3.world import fact_key

                key = fact_key(record)
                bits = tuple(int(bit) for bit in stable_hash_bits(f"{key[1]}:{record.value}"))
                noise_codes[bits] += 1
    collisions = {",".join(names): len(names) for names in codes.values() if len(names) > 1}
    noise_collisions = sum(count - 1 for count in noise_codes.values() if count > 1)
    return {
        "semantic_pairs": sum(len(names) for names in codes.values()),
        "semantic_buckets": len(codes),
        "semantic_collisions": collisions,
        "noise_facts_seeds_0_19": noise_count,
        "noise_hash_buckets": len(noise_codes),
        "noise_extra_facts_sharing_a_bucket": noise_collisions,
    }


def _play_dqn(episode, agent) -> dict:
    greedy = Greedy(agent)
    stats, transitions, views = rollout(
        episode, greedy, capacity=4, limit=2, horizon=200, explore=False, trace=True
    )
    margins = []
    q_std = []
    for view in views:
        if not view.q_values or len(view.q_values) < 2:
            continue
        ordered = sorted(view.q_values, reverse=True)
        margins.append(ordered[0] - ordered[1])
        q_std.append(float(np.std(view.q_values)))
    lengths = [item.n_steps for item in transitions]
    rewards = [item.reward for item in transitions]
    return {
        "stats": stats,
        "views": views,
        "margins": margins,
        "q_std": q_std,
        "lengths": lengths,
        "rewards": rewards,
        "readmission_decisions": sum(item.readmission for item in views),
        "queries": [
            {
                "t": query["t"],
                "kind": query["kind"],
                "attribute": query["attribute"],
                "outcome": query["outcome"],
            }
            for view in views
            for query in view.following
        ],
    }


def _play_lru(episode) -> dict:
    world = WorldLog()
    store = TemporalStore(4)
    hits = absent = retrieval = 0
    queries = []
    rejects = 0
    for event in episode.events:
        if isinstance(event, FactEvent):
            record = episode.record(event.record_id)
            ingest = world.ingest(record)
            if ingest.kind == "duplicate" and store.contains(ingest.version.version_id):
                continue
            if store.has_room():
                store.admit(ingest.version, record.t_from)
            else:
                store.evict(victim(store, "lru"))
                store.admit(ingest.version, record.t_from)
            continue
        needed = required_versions(world, event.query)
        returned = retrieve(world, store, event.query, 2)
        outcome = classify(needed, store, returned)
        if outcome == "hit":
            hits += 1
        elif outcome == "absent":
            absent += 1
        else:
            retrieval += 1
        queries.append(
            {
                "t": event.query.t_query,
                "kind": event.query.kind,
                "attribute": event.query.attribute,
                "outcome": outcome,
                "needed": [version.version_id for version in needed],
                "supersession": any(version.supersedes is not None for version in needed)
                or len(world.chains.get((event.query.entity, event.query.attribute), [])) > 1,
            }
        )
        if returned:
            store.mark_retrieved(returned, event.query.t_query)
    return {"hits": hits, "absent": absent, "retrieval": retrieval, "queries": queries, "rejects": rejects}


def _play_dqn_detail(episode, agent) -> dict:
    """DQN trace with the version ids each miss was missing."""
    world = WorldLog()
    store = TemporalStore(4)
    mix = QueryMix()
    greedy = Greedy(agent)
    rejected: set[int] = set()
    evicted: set[int] = set()
    readmitted_offer: set[int] = set()
    margins = []
    feature_rows = []
    victim_rows: list[np.ndarray] = []
    global_by_step = []
    queries = []
    lengths_pending = 0
    transition_lengths = []
    transition_rewards = []
    pending_reward = 0.0
    gamma = 0.99
    discount = 1.0
    open_transition = False
    for event in episode.events:
        if isinstance(event, FactEvent):
            record = episode.record(event.record_id)
            ingest = world.ingest(record)
            if ingest.kind == "duplicate" and store.contains(ingest.version.version_id):
                if open_transition:
                    lengths_pending += 1
                continue
            actions = build_actions(world, store, ingest.version, mix, event.t, 200, 4, 2)
            if open_transition:
                transition_lengths.append(lengths_pending)
                transition_rewards.append(pending_reward)
            index = greedy.act(actions, explore=False)
            values = greedy.last_values() or []
            if len(values) >= 2:
                ordered = sorted(values, reverse=True)
                margins.append(ordered[0] - ordered[1])
            feature_rows.append(actions.features[index])
            for row in actions.features:
                if row[2] == 1.0:
                    victim_rows.append(row[3 : 3 + VERSION_DIM])
            global_by_step.append(actions.features[0, VICTIM_DIM + CANDIDATE_DIM :])
            label = actions.labels[index]
            if ingest.kind == "duplicate":
                readmitted_offer.add(ingest.version.version_id)
            if label == "reject":
                rejected.add(ingest.version.version_id)
            elif label == "admit":
                store.admit(ingest.version, event.t)
            else:
                victim_id = actions.version_ids[index]
                evicted.add(victim_id)
                store.evict(victim_id)
                store.admit(ingest.version, event.t)
            open_transition = True
            lengths_pending = 0
            pending_reward = 0.0
            discount = 1.0
            continue
        needed = required_versions(world, event.query)
        returned = retrieve(world, store, event.query, 2)
        outcome = classify(needed, store, returned)
        reward = 1.0 if outcome == "hit" else 0.0
        if open_transition:
            pending_reward += discount * reward
            discount *= gamma
            lengths_pending += 1
        mix.observe(event.query.attribute)
        missing = [version.version_id for version in needed if not store.contains(version.version_id)]
        queries.append(
            {
                "t": event.query.t_query,
                "kind": event.query.kind,
                "attribute": event.query.attribute,
                "outcome": outcome,
                "needed": [version.version_id for version in needed],
                "missing": missing,
                "supersession": any(version.supersedes is not None for version in needed)
                or len(world.chains.get((event.query.entity, event.query.attribute), [])) > 1,
                "readmission_related": any(
                    version.version_id in readmitted_offer for version in needed
                ),
                "missing_was_rejected": any(version_id in rejected for version_id in missing),
                "missing_was_evicted": any(version_id in evicted for version_id in missing),
            }
        )
        if returned:
            store.mark_retrieved(returned, event.query.t_query)
    if open_transition:
        transition_lengths.append(lengths_pending)
        transition_rewards.append(pending_reward)
    victim_usage = []
    victim_age = []
    victim_recency = []
    candidate_readmit = []
    for row in feature_rows:
        candidate = row[VICTIM_DIM : VICTIM_DIM + CANDIDATE_DIM]
        candidate_readmit.append(float(candidate[-1]))
    return {
        "queries": queries,
        "margins": margins,
        "lengths": transition_lengths,
        "rewards": transition_rewards,
        "globals": global_by_step,
        "readmit_bit": candidate_readmit,
        "rejected": len(rejected),
        "evicted": len(evicted),
        "feature_matrix": np.stack(feature_rows) if feature_rows else np.zeros((0, FEATURE_DIM)),
        "victim_matrix": np.stack(victim_rows) if victim_rows else np.zeros((0, VERSION_DIM)),
    }


def matched(agent_name: str) -> dict:
    agent = _load(PHASE2 / agent_name / "model.pt")
    totals = defaultdict(int)
    margins: list[float] = []
    lengths: list[int] = []
    rewards: list[float] = []
    readmit_bits: list[float] = []
    suite_global: dict[str, list[np.ndarray]] = {suite: [] for suite in SUITES}
    feature_chunks = []
    victim_chunks = []
    for suite in SUITES:
        for seed in DEV:
            if seed in range(50000, 50030):
                raise RuntimeError("refusing test seed")
            episode = generate_episode(RunConfig(), seed, suite)
            dqn = _play_dqn_detail(episode, agent)
            lru = _play_lru(episode)
            assert len(dqn["queries"]) == len(lru["queries"])
            margins.extend(dqn["margins"])
            lengths.extend(dqn["lengths"])
            rewards.extend(dqn["rewards"])
            readmit_bits.extend(dqn["readmit_bit"])
            if dqn["globals"]:
                suite_global[suite].append(np.mean(np.stack(dqn["globals"]), axis=0))
            if dqn["feature_matrix"].size:
                feature_chunks.append(dqn["feature_matrix"])
            if dqn["victim_matrix"].size:
                victim_chunks.append(dqn["victim_matrix"])
            for left, right in zip(dqn["queries"], lru["queries"]):
                assert (left["t"], left["kind"], left["attribute"]) == (
                    right["t"],
                    right["kind"],
                    right["attribute"],
                )
                totals["queries"] += 1
                totals[f"dqn_{left['outcome']}"] += 1
                totals[f"lru_{right['outcome']}"] += 1
                if left["outcome"] == "hit" or right["outcome"] != "hit":
                    continue
                totals["lru_hit_dqn_miss"] += 1
                totals[f"miss_kind_{left['kind']}"] += 1
                if left["supersession"]:
                    totals["miss_after_supersession"] += 1
                if left["readmission_related"]:
                    totals["miss_readmission_related"] += 1
                if left["missing_was_rejected"]:
                    totals["miss_missing_version_was_rejected"] += 1
                if left["missing_was_evicted"]:
                    totals["miss_missing_version_was_evicted"] += 1
                if left["outcome"] == "absent":
                    totals["miss_outcome_absent"] += 1
    matrix = np.concatenate(feature_chunks, axis=0)
    candidate = matrix[:, VICTIM_DIM : VICTIM_DIM + VERSION_DIM]
    victims = np.concatenate(victim_chunks, axis=0)
    names = [
        "age",
        "recency",
        "usage",
        "log_usage",
        "confirmations",
        "confirm_age",
        "open",
        "partner",
    ]
    # Offsets inside the version block.
    offsets = {
        "open": 17,
        "age": 18,
        "recency": 19,
        "usage": 20,
        "log_usage": 21,
        "confirmations": 22,
        "confirm_age": 23,
        "partner": 25,
    }
    def _stats(block: np.ndarray) -> dict:
        return {
            name: {
                "mean": float(block[:, index].mean()),
                "std": float(block[:, index].std()),
                "min": float(block[:, index].min()),
                "max": float(block[:, index].max()),
            }
            for name, index in offsets.items()
        }

    feature_std = {"candidate": _stats(candidate), "resident_victims": _stats(victims)}
    centroids = {}
    for suite, rows in suite_global.items():
        stacked = np.stack(rows)
        # lifetime mix is global[3+8 : 3+16] within the global block
        centroids[suite] = np.mean(stacked[:, 11:19], axis=0).round(4).tolist()
    distances = {}
    order = list(SUITES)
    for left in range(len(order)):
        for right in range(left + 1, len(order)):
            a = np.array(centroids[order[left]])
            b = np.array(centroids[order[right]])
            distances[f"{order[left]}__{order[right]}"] = float(np.abs(a - b).sum())
    return {
        "counts": dict(totals),
        "margin_mean": float(np.mean(margins)),
        "margin_median": float(np.median(margins)),
        "margin_p90": float(np.quantile(margins, 0.9)),
        "margin_frac_below_0_05": float(np.mean(np.array(margins) < 0.05)),
        "margin_frac_below_0_5": float(np.mean(np.array(margins) < 0.5)),
        "legal_q_std_mean": None,
        "transition_count": len(lengths),
        "L_mean": float(np.mean(lengths)),
        "L_median": float(np.median(lengths)),
        "L_p90": float(np.quantile(lengths, 0.9)),
        "L_frac_0": float(np.mean(np.array(lengths) == 0)),
        "R_mean": float(np.mean(rewards)),
        "R_frac_0": float(np.mean(np.array(rewards) == 0)),
        "R_frac_below_1": float(np.mean(np.array(rewards) < 1)),
        "readmission_bit_rate": float(np.mean(readmit_bits)),
        "candidate_feature_stats": feature_std,
        "suite_lifetime_query_centroids": centroids,
        "suite_centroid_l1": distances,
        "names_checked": names,
    }


def gradient_probe(agent_name: str) -> dict:
    agent = _load(PHASE2 / agent_name / "model.pt")
    probe = DoubleDQN(seed=0, warmup=0, batch_size=64)
    probe.online.load_state_dict(agent.online.state_dict())
    probe.target.load_state_dict(agent.target.state_dict())
    collected = []
    for index, suite in enumerate(SUITES):
        episode = generate_episode(RunConfig(), 1000 + index, suite)
        _, transitions, _ = rollout(
            episode, Greedy(agent), capacity=4, limit=2, horizon=200, explore=False
        )
        collected.extend(transitions)
        if len(collected) >= 64:
            break
    batch = collected[:64]
    chosen = torch.from_numpy(np.stack([item.chosen for item in batch]))
    target = probe.td_targets(batch)
    predicted = probe.online(chosen)
    loss = torch.nn.functional.smooth_l1_loss(predicted, target.detach())
    probe.optimizer.zero_grad()
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(probe.online.parameters(), 1.0)
    return {
        "note": "One batch from greedy rollouts of train seeds 1000-1003. Not the training replay.",
        "batch": len(batch),
        "loss": float(loss.detach()),
        "grad_norm_before_clip_return": float(grad),
        "target_q_mean": float(target.mean()),
        "target_q_std": float(target.std()),
        "predicted_q_mean": float(predicted.mean().detach()),
        "predicted_q_std": float(predicted.std().detach()),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "curves": learning_curves(),
        "hash": hash_audit(),
        "matched": {name: matched(name) for name in ("seed_0", "seed_1", "seed_2")},
        "gradient_probe_seed_1": gradient_probe("seed_1"),
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(OUT / "summary.json")


if __name__ == "__main__":
    main()
