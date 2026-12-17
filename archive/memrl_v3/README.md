# MemRL 3.0

Phase 1 is a keyed temporal store, a value-and-time checker, deterministic retrieval, and the FIFO, LRU, and LFU baselines. Phase 2 adds a candidate-relative Double DQN agent that decides reject, admit, or replace. Retrieval stays deterministic.

v1 (`memrl/`) and v2 (`memrl_v2/`) are not modified. Episodes come from the v2 generator. Intervals are rebuilt here: a repeated current value is a confirmation, and a new value closes the previous interval. Queries are scored against those versions, not against v2 record ids.

## Layout

| Path | Role |
| --- | --- |
| `world.py` | Version log and interval rules |
| `store.py` | One budget `C` over stored versions |
| `retrieve.py` | Current, historical, and change lookup; hit, absent miss, retrieval miss |
| `baselines.py` | FIFO, LRU, LFU, unlimited diagnostic |
| `env.py` | Cache-baseline episode loop |
| `features.py` | Online candidate, victim, and global features |
| `rollout.py` | Semi-Markov decisions and bundled query returns |
| `dqn.py` | Shared scorer, replay, Double DQN |
| `../tests/test_v3_memory.py` | Store invariants |
| `../tests/test_v3_dqn.py` | Bellman and action-legality tests |
| `../experiments/v3/evaluate_dev.py` | Seeds `0–99` only |
| `../experiments/v3/train_dqn.py` | Train on seeds `1000–1999` |
| `../experiments/v3/evaluate_agent.py` | Compare with FIFO, LRU, and LFU |

Noise facts each get their own key, so one junk sentence does not supersede another. A repeated open value that is still stored only updates confirmations, `last_confirmed`, and provenance. The same restatement after eviction is a readmission of that version: same id, same `t_from`, no new interval. FIFO orders residents by the latest admission time. LRU and LFU increment usage only when lookup returns a version. Admission and readmission do not.

## Run

From the repository root:

```bash
python -m pytest tests/test_v3_memory.py -q
python experiments/v3/evaluate_dev.py
```

The grid writes `experiments/v3/results/dev_grid.csv`, `dev_summary.json`, and `dev_config.json`. It refuses seeds `50000–50029`.

On seeds `0–99`, with readmission of an evicted open value, the unlimited diagnostic still scores 1.0 at `K = 2`. Mean FIFO success at that `K` is 0.552, 0.710, 0.818, 0.906, and 0.983 at `C = 4, 8, 16, 32, 64`. The gaps against unlimited are 0.448, 0.290, 0.182, 0.094, and 0.017. The rule keeps every capacity whose gap is at least 0.05 and then takes the smallest, so the operating point remains **`C = 4`, `K = 2`**. The Phase 1 grid, before readmission, is in `experiments/v3/results/phase1/`. `K = 4` matches `K = 2` because lookup never pads. `K = 1` turns change queries into retrieval misses.

`C = 8, 16, 32` are also below the 0.05 line. They are in the grid for later comparison. Phase 2 trains at the locked point **`C = 4`, `K = 2`**.

## Agent

A decision happens only when a new version is created, or when an evicted open version is restated. A stored duplicate updates confirmation metadata and is not an action. The legal set is always reject, plus either the free seat or one replacement per resident. One MLP, hidden width 64, scores every legal row with the same weights. The input is the victim block (reject, free seat, or a resident), the candidate block, and the global block. Slot index is not a feature. `t_to` is not a feature. Query histograms contain only queries already seen.

Victim and candidate blocks use the attribute one-hot, a noise bit, eight deterministic hash bits of `attribute:value`, open/closed, age since `t_from`, age since last access, usage and log usage, confirmation count and age since last confirmation, whether this version already superseded another, and whether that other endpoint is currently stored. Resident rows also say whether they share the candidate's key and value. The candidate row says whether the offer is a readmission (`confirmations > 1`). Globals are occupancy over `C`, progress through the 200-step horizon, `K/4`, and the recent, lifetime, and recent-minus-lifetime query-attribute mixes.

Rewards between decisions are bundled. For L steps, `R_L = Σ γ^{k-1} r_{t+k}` and the bootstrap is multiplied by `γ^L`, with `γ = 0.99`. A query hit is 1 and every other step is 0. The episode's final queries belong to the terminal transition, whose target is `R_L` with no bootstrap. The next state's rows are built for the next candidate before that action is applied.

Starting hyperparameters, unchanged after the run: 1,000 episodes, replay 50,000, batch 64, ε from 1.0 to 0.05, learning rate `1e-3`, target copy every 250 updates, Huber loss, gradient clip 1.0, warmup 500 transitions. Training seeds are `1000–1999`, one episode each, suites round-robin. Validation during training is greedy on seeds `5000–5007`. Test seeds `50000–50029` are refused.

## Run

```bash
python3 -m pytest tests/test_v3_memory.py tests/test_v3_dqn.py -q
python3 experiments/v3/train_dqn.py 1000
python3 experiments/v3/evaluate_agent.py
```

`train_dqn.py` writes `experiments/v3/results/phase2/seed_{0,1,2}/` (`episodes.jsonl`, `model.pt`, `curves.png`, `config.json`). A shorter smoke run writes `phase2/debug/`. `evaluate_agent.py` writes `comparison.json`, `trace.md`, and `trace.json`. It reads the Phase 1.1 summary and does not rewrite it.

Checkpoints store the networks and the optimizer. They do not store the replay buffer, so a resumed run would fill a new buffer.

## Held-out result at C=4, K=2

Seeds `0–99`, four suites. Retrieval-miss rate is 0 for every policy, so every miss is absence. Macro success is the unweighted mean of the four suites.

| Policy | Stationary | Rare-critical | Supersession | Shift | Macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| FIFO | 0.552 | 0.639 | 0.444 | 0.574 | 0.552 |
| LRU | 0.569 | 0.663 | 0.455 | 0.596 | 0.571 |
| LFU | 0.347 | 0.435 | 0.254 | 0.320 | 0.339 |
| DQN seed 0 | 0.472 | 0.543 | 0.333 | 0.428 | 0.444 |
| DQN seed 1 | 0.512 | 0.564 | 0.376 | 0.521 | 0.493 |
| DQN seed 2 | 0.483 | 0.609 | 0.340 | 0.474 | 0.476 |

Double DQN beats LFU and loses to FIFO and LRU on this split. The three seeds agree about that ordering. On the trace (`seed_1`, stationary, generator seed 0, t=10) the five legal Q-values lie between 26.27 and 26.45, so the learned advantage of a replacement is much smaller than the state value. Greedy validation on seeds `5000–5007` ended at 0.450, 0.485, and 0.490. The supervised ranker is not in this phase. Seeds `50000–50029` were not evaluated.

## Phase 2.2 optimisation screen

Three runs start from the Phase 2 settings and change one knob. The shared screening seed is agent seed 1. Results are in `experiments/v3/results/phase2_2/`. The Phase 2 checkpoints are unchanged.

```bash
python3 experiments/v3/train_phase2_2.py
python3 experiments/v3/train_phase2_2.py seed=0 C_target_interval
python3 experiments/v3/train_phase2_2.py seed=2 C_target_interval
```

On seeds `0–99`, seed 1 scores 0.417 with returns multiplied by 0.1, 0.489 with gradient clip 10, and 0.514 with a target copy every 2,000 updates. The Phase 2 seed 1 control is 0.493. FIFO is 0.552 and LRU is 0.571. The slower target, repeated on seeds 0 and 2, scores 0.478 and 0.459. That setting is not adopted. Clip 10 never fired; the mean pre-clip norm was 1.56, so a clip of 1.0 does bind, and removing it did not raise query success.
