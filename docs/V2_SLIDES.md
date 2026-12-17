# MemRL 2.0 — slide outline

Twelve slides. Each block is one slide. Figures are suggestions for a deck, not files in the repository. Numbers match `docs/V2_REPORT.md` and `experiments/v2/results/eval_ideal.csv`.

---

## Slide 1 — Problem and motivation

**Title:** Learning what to keep under a memory budget

**On the slide:**

- An agent cannot keep every fact.
- A fact is useful only if a later query can be answered from it.
- The decision is delayed: storing a fact pays nothing until a query arrives.
- MemRL 2.0 asks a PPO policy to make that keep-or-replace decision.

**Visual:** A short timeline. A fact arrives at step 10, a query arrives at step 40, and the reward appears only on the query.

**Say:** Version 1 showed that a policy which cannot point at a slot loses to ordinary caches. This project gives the policy a slot.

---

## Slide 2 — What version 1 could not do

**Title:** The earlier agent never named a memory

**On the slide:**

- Version 1 is unchanged and is a different benchmark.
- Its Q-learning state did not identify which fact was in which slot.
- Retrieval and storage were tied together in one action set.
- On that benchmark, FIFO, LRU, and LFU finished ahead of Q-learning.

**Visual:** Two columns. Left: "one summary vector, six coarse actions." Right: "eight stable slots, one write or ignore."

**Say:** We did not retune version 1. We built a separate environment in which the action is a slot.

---

## Slide 3 — MemRL 2.0 architecture

**Title:** One policy for memory, one frozen ranker for answers

**On the slide:**

- Fact arrives → PPO chooses ignore or a slot write.
- Query arrives → the shared ranker returns at most 2 stored records.
- Reward is 1 if the retrieval is correct, else 0.
- Change detection counts only when both the old and the new value are retrieved.
- No language model is in the training loop or the demo.

**Visual:** A block diagram with three boxes: stream, slot bank (C = 8), ranker (K = 2). The PPO arrow touches only the fact path.

---

## Slide 4 — Memory and actions

**Title:** Slots stay put

**On the slide:**

- Eight slots. Index \(i\) is always action \(i+1\).
- Action 0 ignores the fact. Reward on a fact step is 0.
- A write into an empty slot keeps the fact. A write into a full slot replaces it.
- The policy sees occupancy, age, usage, kind, and whether the new fact shares a key with a resident.
- The checker knows when a value expired. That timestamp is not given to the policy as a feature.

**Visual:** An 8-cell bank. One cell highlighted as "replace", one as "empty write", and a caption "other cells do not move."

---

## Slide 5 — PPO

**Title:** A deep set over slots

**On the slide:**

- Shared encoder for every slot, conditioned on the candidate and the query mix.
- Pool = mean of occupied slots.
- Write logit depends on that slot. Ignore logit depends on the pool.
- Critic is trained on facts and queries.
- Actor loss uses fact steps only.
- \(\gamma = 0.99\), \(\lambda = 0.95\), clip 0.2, entropy 0.01.

**Visual:** Small sketch of eight encodings, an average pool, nine logits (ignore + 8 slots), and a value head.

**Say:** Query steps are in the trajectory so the critic sees the bank that was just asked. The ranker chose those records, so the actor is not updated on them.

---

## Slide 6 — Utility features and the ranker

**Title:** Two frozen models, not two policies

**On the slide:**

- Utility model predicts remaining uses and delay. It is fit offline and then frozen.
- With-utility PPO appends those two numbers (width 21). Without-utility PPO does not (width 19).
- The ranker is trained separately and shared by every method.
- Submitted hash: `8b8e6c475e7b69f3`.
- Its threshold is 0, so a non-empty bank always yields the top 2 records.

**Visual:** One ranker block with arrows into PPO, FIFO, LRU, LFU, and greedy. A lock icon on the utility network.

**Say:** If PPO beats FIFO, the difference is the bank, not a better retriever.

---

## Slide 7 — Baselines and suites

**Title:** Same environment, eight banks

**On the slide:**

- Baselines: no memory, random, FIFO, LRU, LFU, greedy utility, and both PPO variants.
- Suites: stationary, rare critical, supersession, randomized shift.
- Held-out seeds `50000–50029` (30). Training seeds were `1000–1999`.
- Seeds 0–2 are a development trace only.

**Visual:** A 4-by-8 grid icon, captioned "30 episodes × 4 suites × 8 policies = 960 rows."

---

## Slide 8 — Training setup

**Title:** What was actually run

**On the slide:**

- 1,000 episodes per policy, CPU, no language model.
- 8 episodes per update, 4 epochs, minibatch 256, Adam \(3 \times 10^{-4}\).
- Last-update training success about 0.63 for both policies.
- Explained variance about 0.93. Entropy fell from 2.20 to about 1.55–1.61.
- Largest action share stayed near 0.14. The policies did not collapse to one slot.

**Visual:** Two lines, training success and explained variance against update, from `ppo_utility_curve.csv` and `ppo_plain_curve.csv`. Mark that the dev-slice line is not the test.

---

## Slide 9 — Results

**Title:** 30 held-out seeds, mean success

**On the slide:**

| Policy | Stationary | Rare critical | Supersession | Shift |
| --- | ---: | ---: | ---: | ---: |
| PPO + utility | 0.704 | 0.764 | 0.339 | 0.753 |
| PPO, no utility | 0.689 | 0.808 | 0.302 | 0.748 |
| FIFO | 0.624 | 0.703 | 0.378 | 0.695 |
| LRU | 0.619 | 0.732 | 0.377 | 0.691 |
| Random | 0.496 | 0.585 | 0.318 | 0.537 |
| LFU | 0.348 | 0.441 | 0.280 | 0.324 |
| Greedy utility | 0.342 | 0.479 | 0.241 | 0.323 |
| No memory | 0.000 | 0.000 | 0.000 | 0.000 |

**Visual:** Grouped bars for the four suites. Highlight FIFO above both PPO bars on supersession only.

**Say:** PPO is ahead of FIFO and LRU on three suites and behind them on supersession. It is ahead of LFU, greedy utility, random, and no-memory on all four. No significance claim.

---

## Slide 10 — Supersession

**Title:** Recency keeps the pair that change-detection needs

**On the slide:**

- A change query fails unless both endpoints are retrieved.
- FIFO success 0.378, LRU 0.377, PPO with utility 0.339, PPO without 0.302.
- Average absent misses per episode: FIFO 43.3, PPO with utility 49.6, PPO without 53.1.
- Stale current answers: FIFO 4.5, PPO with utility 8.4, LFU 20.5.
- FIFO's sliding window matches a value that keeps changing. PPO drops an endpoint more often.

**Visual:** Two slots. Left: old value and new value both present, labeled success. Right: only the new value, labeled failure.

---

## Slide 11 — Limitations

**Title:** What this table does not show

**On the slide:**

- Utility features help on three suites and hurt on rare-critical (0.764 versus 0.808). They are not a general gain.
- The ranker and the utility model were fit on four seeds each, and the ranker never abstains.
- LFU looks weak because frequently retrieved stale values stay in the bank.
- Three development seeds are not a result.
- Structured episodes are not a dialogue task.

**Visual:** A single callout on the rare-critical pair of bars, "utility features are lower here."

---

## Slide 12 — Conclusion and demo

**Title:** A slot-level PPO agent, with the losses left in the table

**On the slide:**

- The policy chooses a slot. The ranker answers. The checker is temporal.
- On the 30-seed table, PPO beats the frequency and utility baselines and does not beat FIFO or LRU when values are superseded.
- Demo: `streamlit run app/memrl_v2_demo.py`
- The demo uses the trained checkpoints, the same environment, and no language-model API.

**Visual:** Screenshot of the eight-slot bank with one "replaced" row and a change-detection query showing both endpoints.

**Say:** The course result is a runnable policy and an honest comparison, not a win on every suite.
