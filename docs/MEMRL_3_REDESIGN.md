# MemRL 3.0 — Audit and Redesign

**Status:** Decision gate. No `memrl_v3` code, no training, and no edits to MemRL v1 or v2 until this document is approved.  
**Date:** 1 November 2026.  
**What was inspected:** `memrl/`, `memrl_v2/`, `experiments/v2/`, `tests/`, `docs/RESEARCH_REDESIGN.md`, `docs/V2_REPORT.md`, `docs/V2_SLIDES.md`, the v2 checkpoints' logs and `experiments/v2/results/eval_ideal.csv`. Stream statistics below were computed by calling `generate_episode` on held-out seeds `50000–50029`. No policy was trained and no result file was overwritten.

Claim tags: **Verified** means read from current source or recomputed from it. **Published** means taken from `docs/V2_REPORT.md` and checked against `eval_ideal.csv`. **Recommendation** is the design proposed for approval.

---

## 0. Recommendation in one page

The slot-writing PPO agent should not be the centre of MemRL 3.0. It is a finished baseline. The memory problem it was trained on is mostly an id-cache of restated facts.

Verified from the generator and the checker:

- Every episode has 200 events, about 121 facts and 79 queries (`fact_probability = 0.6`).
- The schema has one entity (`user`) and eight attributes. Non-noise facts touch about 7 of those attributes.
- 70–82% of facts repeat an `(attribute, value)` already seen in the episode. `kind="redundant"` and `kind="transient"` are declared in `schema.py` and never emitted.
- The checker in `is_correct` scores **record ids**, not values. A later restatement of the same value becomes the new gold id. An older copy of the same value is a miss.
- Distinct `(attribute, value)` pairs that answer at least one query average **14.8–18.9** per episode. The id-level set of gold records is about 45–54, because restatements mint new ids.
- At `C = 8`, the id-level set of records that still answer a future query exceeds capacity on **87%** of held-out queries. `C = 8` was a course default, not a measured operating point.
- PPO with utility features ignores **0.7%** of facts on the last update and fills the bank (occupancy about 7.7/8). It beats FIFO and LRU on three suites and loses on supersession. In-bank misses are 0.2–2.4% of queries. Failures are absence, not ranking, except that change queries need both endpoints inside `K = 2`.

What to build instead, in a new package, leaving v1 and v2 untouched:

1. **A keyed temporal store.** Capacity `C` counts records. An exact duplicate is a deterministic no-op. A same-key value change closes the old interval and appends history. Cosine similarity never decides contradiction or deletion.
2. **A value-and-time checker** for the new system. Keep the v2 id-checker as a compatibility column so the published table stays interpretable. Do not retune PPO to the new checker.
3. **Two learned values, not one policy head.** Retrieval value ranks records already stored. Retention value decides which records deserve a scarce slot. Same-key maintenance is not a learned action.
4. **Primary retention policy:** a candidate-relative utility ranker, fit on the full utility seed range, used as a W-TinyLFU admission rule (admit only when the arrival outranks the worst resident; a small recency window gives new records a chance to be seen). The v2 estimator was the right idea and was fit on four seeds, then demoted to a PPO feature.
5. **RL challenger, not a pre-selected winner:** dueling Double DQN over `{NOOP, REPLACE victim i}` after the deterministic normalizer has run. Off-policy replay matches rare-critical facts and supersession better than another on-policy PPO run. If it does not beat the utility ranker and the cache baselines under the same `C` and `K`, the report says so.
6. **Retrieval:** structural key match first, then a non-parametric Q update in the style of Zhang et al. (arXiv:2601.03192) on the records that were actually returned. That paper solves retrieval among experiences for a frozen LLM. It does not solve admission under a hard cap. Its benchmark numbers do not transfer.
7. **Embeddings stay off the four existing suites.** Surface text is the template `The user's {attribute} is {value}.` A local encoder would rediscover the attribute id. One new paraphrase suite, with the schema hidden from the policy, is the measurement of whether semantic recall earns its cost.

The 0/1 query reward stays the objective. No bonus for ignoring.

---

## 1. Audit of the implementations

### 1.1 MemRL v1

**Verified.** `InfoStreamEnv` is a Gymnasium loop. `MemoryManager` is a separate SQLite demo. They do not share a representation.

| Piece | What the code does |
| --- | --- |
| Horizon | `max_steps = 100`. Fact with probability 0.6, otherwise a query. |
| Actions | 6. Fact: `IGNORE`, `STORE`, `REPLACE` (environment picks the weakest item). Query: `RETRIEVE_0/1/3`. |
| Observation | 9 floats. The table never sees item text, topic identity, or any resident except a summary of the weakest one. |
| Agent | Tabular Q-learning, 405 binned states, one-step update, `α = 0.1`, `γ = 0.95`. `DQNAgent` exists on the same 9-vector and is not in the evaluation table. |
| Reward | Fact steps 0. Query hit `+10`, miss `−8`, `−0.1` per retrieved item, `−0.02` per occupied slot per step. |
| Success | Retrieved ids intersect required fact ids. |

The v1 postmortem in `docs/RESEARCH_REDESIGN.md` §3 still holds: recomputed Q-learning finished behind FIFO, LRU, and LFU because it could not name a slot, and the published Q-learning row was a single unseeded sample. v1 is a reference, not a component to port.

### 1.2 MemRL v2 — what the code actually does

**Verified** against `memrl_v2/`.

The stream (`stream.py`) is a pure function of `(suite, seed, config)`. The bank is not an argument. Queries are fixed before any retention decision. That makes hindsight labels valid.

A record is `(entity="user", attribute, value, kind, t_from, t_to, noisy_importance, supersedes, text)`. Text is always `The user's {attribute} is {value}.` Attributes and values are closed lists in `schema.py`. `t_to` starts at the horizon and is closed only inside the update branch.

The update branch fires with probability 0.08 (0.50 on the supersession suite, plus one forced update after the midpoint). It picks a current record, writes a **different** value, and sets the old record's `t_to` to now. Any other repeat of an attribute does **not** close the old interval. Both records stay "current." `answers()` then picks the one with the greatest `t_from`.

`MemoryBank` is an array of `C` slots. Action `0` ignores. Action `i+1` overwrites slot `i`. Slots are not reordered. There is no `UPDATE`, `DELETE`, or duplicate collapse. `kind` is copied onto the slot. `t_to` is not stored on the slot.

`MemoryEnv.step` gives reward `1` or `0` from `is_correct`. For current and historical queries, one gold id in the retrieved set is enough. For change queries, both endpoints must be retrieved. A fact step rewards 0.

The ranker (`ranker.py`) is a one-hidden-layer scorer on 17 pair features: attribute match, query kind, record kind, hashed value, normalized times, supersession flag, noisy importance. It does not embed text. `ranker_meta.json`: trained on seeds `6000–6003`, tuned on `9000–9003`, five epochs, threshold **0.0**. A non-empty bank always returns `K` records. The approved ranges were `6000–8999` and `9000–9199`.

The utility estimator (`utility.py`) predicts remaining answering queries and delay. `utility_meta.json`: seeds `2000–2003` and `5000–5003`, 5,781 train rows, five epochs. The approved ranges were `2000–4999` and `5000–5199`. PPO freezes it and appends `(û, d̂/T)` in the with-utility run only.

PPO (`ppo.py`) is a deep set: shared MLP, mean pool over occupied slots, per-slot write logit, one ignore logit, critic on the pool. Actor loss on fact steps only. GAE with `γ = 0.99`, `λ = 0.95`. One thousand episodes, seeds `1000–1999`, suite `i mod 4`. CPU.

Baselines in `baselines.py`: none, random, FIFO, LRU, LFU, greedy utility. All of them fill before they evict. FIFO, LRU, and LFU never ignore. Greedy utility admits when `û > 0` and otherwise replaces the minimum `û` if the candidate is better.

### 1.3 Published v2 results

**Published**, and the means match `eval_ideal.csv` (30 seeds, four suites, ranker hash `8b8e6c475e7b69f3`).

| Policy | Stationary | Rare critical | Supersession | Shift |
| --- | ---: | ---: | ---: | ---: |
| PPO with utility | 0.704 | 0.764 | 0.339 | 0.753 |
| PPO without utility | 0.689 | 0.808 | 0.302 | 0.748 |
| FIFO | 0.624 | 0.703 | 0.378 | 0.695 |
| LRU | 0.619 | 0.732 | 0.377 | 0.691 |
| Random | 0.496 | 0.585 | 0.318 | 0.537 |
| LFU | 0.348 | 0.441 | 0.280 | 0.324 |
| Greedy utility | 0.342 | 0.479 | 0.241 | 0.323 |
| No memory | 0.000 | 0.000 | 0.000 | 0.000 |

Last PPO update, from the training logs:

| Run | Train success | Explained variance | Entropy (uniform over 9 acts is 2.20) | Ignore share |
| --- | ---: | ---: | ---: | ---: |
| With utility | 0.633 | 0.929 | 1.55 | 0.007 |
| Without utility | 0.632 | 0.926 | 1.61 | 0.021 |

Miss split on the same CSV. "Absent" means the gold ids were not all in the bank. "In bank" means they were stored and the ranker did not return them.

| Policy | Suite | Absent / query | In bank / query | Stale retrievals / episode | Change hits / change queries |
| --- | --- | ---: | ---: | ---: | ---: |
| PPO+utility | Stationary | 0.293 | 0.004 | 1.3 | 0.03 / 7.9 |
| PPO+utility | Rare critical | 0.219 | 0.020 | 4.2 | — |
| PPO+utility | Supersession | 0.636 | 0.024 | 8.4 | 1.40 / 23.6 |
| PPO+utility | Shift | 0.247 | 0.002 | 1.3 | 0.20 / 7.5 |
| FIFO | Supersession | 0.554 | 0.068 | 4.5 | 2.53 / 23.6 |
| LFU | Supersession | 0.696 | 0.023 | 20.5 | 1.57 / 23.6 |

Retrieval is not the main leak at `K = 2` on these suites. The ranker, weak as its fit is, almost always surfaces a stored gold id when the query needs one id. Change queries are the exception: success requires both endpoints in the top two, and every policy's change-hit rate is low. FIFO is the least bad on supersession because a sliding window of recent ids matches a checker that crowns the latest id.

Utility features are mixed, as the report says: they help stationary, supersession, and shift by small amounts and hurt rare-critical (0.764 vs 0.808). The estimator was not given the seed range the redesign approved.

---

## 2. Diagnosis

These are properties of the current system, not a defence of it.

**The bank does not use the structure the stream already has.** Entity, attribute, value, validity, and supersession are known at generation time. The policy sees a hash of the entity, a scalar attribute coordinate, a hash of `attribute:value`, and six kind bits. Two of those kind bits (`transient`, `redundant`) are always zero. Nothing in `apply()` closes an interval or drops a duplicate.

**The checker then punishes consolidation.** `answers()` returns record ids. Restating `language=java` creates a new gold id and leaves the previous interval open, so the stored copy becomes the wrong id. Under that rule, ignoring a restatement is usually wrong, which is why a competent PPO almost never ignores. The low ignore rate is the objective talking, not an entropy bug. Entropy at the end (1.55–1.61) is still spread across the eight write actions.

**LFU looks weak for the same reason.** Usage sticks to an old id. Later queries want a newer id of the same value, or a newer value whose interval was actually closed. LFU's stale-retrieval count on supersession (20.5 per episode) is real, and so is its absent-miss rate (0.70). Frequency of retrieval is a poor statistic when the identity of the "same" fact keeps changing.

**`C = 8` is below the useful set.** See §3. A policy that plays perfectly under the id checker still cannot hold the records that will be asked. Beating FIFO by four points of success at this capacity is a small movement inside a large structural miss rate.

**Credit assignment is not the first failure.** Explained variance near 0.93 says the critic fits training returns. The actor then uses that signal to fill the bank. A larger `γ` or a different algorithm on the same slot action will rediscover "write the newest id into some slot."

**Semantic embeddings do not fix this stream.** There is nothing to paraphrase. "Related but not redundant" (learning Python versus preferring Java) is not generated. Those sentences would be different attributes, and the generator already separates attributes. An embedding threshold would be a worse contradiction detector than the key.

---

## 3. Environment and capacity

Computed from `generate_episode(RunConfig(), seed, suite)` for 30 held-out seeds per suite. Means.

| Quantity | Stationary | Rare critical | Supersession | Shift |
| --- | ---: | ---: | ---: | ---: |
| Facts / episode | 120.3 | 121.0 | 122.0 | 119.2 |
| Queries / episode | 79.7 | 79.0 | 78.0 | 80.8 |
| Fact rate | 0.60 | 0.61 | 0.61 | 0.60 |
| Distinct attributes (non-noise) | 7.7 | 7.8 | 7.1 | 7.0 |
| Distinct `(attribute, value)` | 33.7 | 21.8 | 27.7 | 36.2 |
| Repeat of an existing triple | 0.72 | 0.82 | 0.77 | 0.70 |
| Explicit supersession (new value, interval closed) | 0.081 | 0.081 | 0.494 | 0.076 |
| Same attribute, interval left open | 89.7 facts | 103.4 | 47.1 | 89.1 |
| Record ids that answer a later query | 0.38 | 0.36 | 0.45 | 0.39 |
| Record ids that never do | 0.62 | 0.64 | 0.55 | 0.61 |
| Distinct answer values | 14.8 | 15.1 | 15.8 | 18.9 |
| of which appear in a current-value query | 13.8 | 15.1 | 11.2 | 18.1 |
| of which appear in a historical or change query | 7.1 | 0.0 | 13.7 | 7.1 |
| Noise facts | 13.3 | 0 | 7.6 | 14.1 |
| Change queries | 7.9 | 0 | 23.6 | 7.5 |
| Queries with a non-empty gold set | all | all | all | all |

Query mix follows the generator, not a learned policy. Stationary and shift are about 75% current / 15% historical / 10% change, except the rare-critical suite forces current queries and sends about a quarter of them at the allergy. Supersession draws 40% current / 30% historical / 30% change.

Peak count of simultaneously open non-noise intervals is about 97, 111, 54, and 96 on the four suites. That number is the uncollapsed catalog, not the amount of information. After grouping by value, the facts that matter are the 15–19 answer values.

**Id-level working set.** At a query, count record ids that answer this or a later query. Mean size is 26, 23, 33, and 26. Share of queries where that count exceeds a budget:

| Budget | Queries whose remaining gold ids exceed it |
| ---: | ---: |
| 4 | 0.940 |
| 8 | 0.872 |
| 16 | 0.724 |
| 32 | 0.389 |
| 64 | 0.000 |

`C = 64` covers the id-level set because there are only about 45–54 gold ids in an episode, and they are not all live at once. That does not make 64 the right design point. It shows that 8 was chosen below the live set of the checker the agent was scored with.

**Where misses come from, at the published `(C, K) = (8, 2)`.** For PPO with utility, 96–99% of misses on stationary, rare-critical, and shift are absence. On supersession, absence is still about 96% of misses (49.6 absent vs 1.9 in-bank per episode). Ranking is not why the table looks the way it does. Change-query success is a joint failure: both endpoints must be kept, and both must occupy the two retrieved positions. `K = 1` cannot score a change query as correct. `K = 2` can, only if the ranker returns exactly that pair.

**Why a capacity sweep is required.** The four published numbers are one cell of a grid the stream does not justify. Fair comparison means the same episodes, the same checker, the same `K`, and the same ranker, with only the retention rule changing inside a cell. A policy trained at one `C` is not evaluated at another `C`; the action dimension and the pressure both change. `K` is swept with retention held fixed, including a perfect-retrieval column (if the gold content is stored, the query counts as a hit). That column separates eviction from ranking. The v2 ranker is not refit inside this sweep.

The grid is `C ∈ {4, 8, 16, 32, 64}` and `K ∈ {1, 2, 4}`. `C = 4` is below the distinct answer-value count on every suite. `C = 16` is the first grid point at the mean of that count. `C = 32` and `C = 64` ask whether spare room still helps once duplicates are collapsed. The pre-registered cell is chosen **after** the deterministic baselines have been run on the grid, and it is the smallest `C` at which a strong cache stops gaining most of its success. It is not assumed to be 8, and it is not chosen by peeking at the RL agent.

---

## 4. Semantic memory representation

### 4.1 What "semantic" needs to mean here

The ten capabilities, judged against this environment:

| Capability | Use it? | Why |
| --- | --- | --- |
| Entity and attribute extraction | Yes, as normalization | The current generator already emits the fields. The bank throws the structure away. On a paraphrase suite the policy must recover the key without being handed the id. |
| Semantic embeddings | Only on the paraphrase suite | Templated text makes them redundant with the attribute coordinate. They are a recall feature, not a logic engine. |
| Duplicate / near-duplicate detection | Yes | Exact triple match is deterministic. Near-duplicate is a measured classifier on the paraphrase suite, with an explicit error rate. |
| Contradiction detection | Yes, by key, not by cosine | Same `(entity, attribute)` and an incompatible value is an update. Different attributes are not a contradiction. "I am learning Python" and "I prefer Java" are two keys. |
| Same-key supersession | Yes, deterministic | Close `[t_from, t_to)`, append the old value to history, install the new value. |
| Temporal validity | Yes | Current queries read the interval that contains `t_query`. Historical queries read the interval that contains `t_ref`. Change queries read the two endpoints of the latest closed update. |
| Relationships | Only the history chain | No query in the four suites needs a general graph. A graph of "related attributes" would invent edges the checker does not score. |
| Redundancy | Yes, as duplicate collapse | The generator's `redundant` kind is unused. Collapse is bookkeeping. |
| Importance and confidence | Confidence only, as a count of confirmations | `noisy_importance` is `0.2 + Gaussian(σ=0.2)` for real attributes and `0.05` for noise. It is not future utility. Do not add another importance network. |
| Relevance to future queries | Retrieval, separate from retention | A fact can be relevant to a query and still be the wrong item to keep if a rarer fact is one slot away from eviction. |

Embeddings do not detect contradiction. Two sentences about programming can be near each other in MiniLM space while being compatible (learning versus preference) or incompatible (Python versus Java as the preferred language). The decision rule is the key and the value, after extraction.

### 4.2 Record

A resident is not a slot. It is a version of a key.

```text
Key:        (entity, attribute)
Version:    value, t_from, t_to, confidence, provenance ids
Chain:      ordered versions of that key
Bookkeeping: usage, last_access, retention score, retrieval Q
Optional:   embedding, used only when the suite does not reveal the key
```

Capacity `C` is the number of versions stored, current plus retained history. Empty "slots" are not part of the action. The map from key to chain is the memory.

History is kept when a later query can still ask for it, and dropped when the budget requires a victim. The store does not delete a superseded version merely because it is superseded. Current-value queries stop using it. Historical and change queries still can.

### 4.3 Fixed slots versus a keyed store

| | Fixed slot array (v2) | Keyed chain under a budget (proposed) |
| --- | --- | --- |
| What `C` limits | Occupied indices | Versions |
| Same-key update | Whatever slot the policy overwrites | Deterministic interval close |
| Duplicate restatement | New occupant, new gold id | No-op, confidence += 1 |
| History | Accidental, if the policy writes a different slot | Explicit, evicted only under the budget |
| Action | `C+1` logits tied to indices | Admit / reject, then a victim among residents |
| Cost | Small tensors, stable indices | A map and a chain. Still tiny at `C ≤ 64` |
| Failure mode | Index aliasing, id churn | A wrong extractor merges two attributes |

The slot array was a reasonable way to give PPO a fixed tensor. It is the wrong data structure once records have keys. A budget remains necessary: distinct answer values already exceed 8, and history on the supersession suite adds versions that current queries do not need. Unbounded memory would hide the decision.

Implementation cost is a Python dict plus a list per key, and a featurizer over the `C` residents. That is smaller than the PPO deep set that already loops over `C` slots in Python.

### 4.4 Extraction, without an LLM call

On the four existing suites the extractor is the identity function on the structured record. The policy is not shown `record_id`, `t_to`, or future queries. It is shown the key, the value, and whether that key is already resident. This is not a new model.

On the paraphrase suite, utterances are generated from the same hidden record with a handful of surface templates ("I prefer Java now", "switched from Python to Java", "still using Java"). The policy sees text, not the attribute id. The extractor is a local model, in this order of preference:

1. Template / keyword matcher for the known vocabulary. This is the ceiling, because the vocabulary is closed, and it is reported as a ceiling.
2. A frozen local encoder (sentence-transformers `all-MiniLM-L6-v2`, or a smaller cached bag-of-words if the dependency is too heavy) plus a linear classifier from embedding to attribute, trained only on the paraphrase training seeds.
3. No API language model in the step loop.

Near-duplicate detection is "classifier agrees on the key and the value," not "cosine above 0.8." The threshold, if one is used as a feature, is fit on validation seeds and published. Errors of the extractor are a logged column. A win that depends on giving the policy the hidden attribute id on this suite is leakage.

---

## 5. Operations

After normalization, the operations that remain are few.

| Operation | Who decides | When |
| --- | --- | --- |
| NOOP on an exact duplicate of a stored current value | Deterministic | Always |
| UPDATE: close the current interval, append history, store the new value | Deterministic | Same key, new value, and the chain still fits in `C` |
| NOOP on noise or a low-value new key | Learned retention policy | New key, or history that does not fit |
| REPLACE: drop one version and store the arrival | Learned retention policy | The budget is full |
| DELETE of a version nothing will ask for | The same victim rule, not a separate action | Only as the victim choice inside REPLACE |
| RETRIEVE at most `K` | Retrieval ranker | Query step. Not a retention action |

`DELETE` as its own action is unnecessary. The only reason to remove a record is to free a unit of capacity, or because a deterministic update has closed it and the history budget (which is the same `C`) cannot hold it. A free-standing delete that does not admit anything just lowers occupancy, and the 0/1 reward never pays for emptiness.

`ADD` into a hole is `REPLACE` with an empty victim. One code path.

Same-key updates are not left to RL. v2 already showed that a slot policy does not reliably keep both endpoints of a change. The interval rule keeps the new value and offers the old value to the eviction rule. The learned decision is whether that old version is worth a slot against the rest of the bank.

Invalid combinations are not actions. The policy never chooses "update a different attribute" or "mark this cosine neighbor as a contradiction."

---

## 6. RL comparison

Two problems stay separate.

**A. Retrieval value.** Given a query and a bank, which stored versions should occupy the `K` positions. The reward is immediate: the query is correct or not. The decision does not change the bank except through usage counts.

**B. Retention value.** Given an arrival and a full bank, which version should be dropped, or whether the arrival should be dropped. The reward is delayed until later queries. Dropping one endpoint of a change makes the other endpoint useless for that query, so values are not fully independent.

| Method | What it actually is | Fit |
| --- | --- | --- |
| v1 tabular Q-learning | 405 bins, cannot name a resident | Reference only. Do not port. |
| v1 DQN | MLP on the same 9-vector | Same rejection. The state is the problem. |
| Zhang et al. 2026 MemRL | Non-parametric `Q ← Q + α(r − Q)` on memories that were retrieved, plus a similarity recall stage. Frozen LLM. Benchmarks are HLE, BigCodeBench, ALFWorld, Lifelong Agent Bench | Reuse the **update** for problem A. Do not treat their task gains as evidence about our cache. They do not evict under a hard `C`. |
| v2 PPO | On-policy clip, slot logits, 0/1 reward | Already measured. Converged to fill-and-spread. Keep the published table. Do not retrain it as the 3.0 agent. |
| DQN | Off-policy Q on a state that names items | Feasible once the state is candidate-relative. Overestimates on a noisy 0/1 target. |
| Double DQN | Online net chooses the argmax, target net evaluates it | The right correction for that overestimate. Replay helps rare-critical and supersession, which PPO sees only as a quarter of episodes. |
| Dueling Double DQN | Splits a state value from an action advantage | Matches this MDP: the bank has a value, and the advantage of evicting victim `i` depends on victim `i`. Preferred RL challenger. |
| A2C, SAC, other actor-critic | Continuous or on-policy variants | SAC is for continuous actions. Another on-policy actor-critic repeats PPO's sample problem. Skip. |
| Contextual bandit on the arrival | One label per fact, no bootstrap | Right for a fact whose usefulness does not depend on what else is stored. Wrong for change pairs. Use it as the supervised ranker, not as the only learner. |
| Supervised hindsight utility | Regress remaining answers from online features. Labels exist because the stream ignores the bank | This is problem B's strongest simple solution. v2 underfit it and then hid it inside PPO. |
| Learning-to-evict (Moschella et al., ICML 2026) | Per-head RL rankers on KV vectors, reward from future attention, trained on GPU traces | Different object. Reuse the idea of ranking by predicted future utility across budgets. Do not port the per-head agents or claim their RULER numbers. |

**Why not lead with Double DQN.** The stream does not depend on the policy, so the number of future queries a version can answer is a function of the episode, available at training time and forbidden at decision time. A regressor trained on that label is a direct answer to retention. A temporal-difference agent has to rediscover it through delayed 0/1 rewards. v2's PPO run is evidence that this rediscovery is noisy: the critic fit the return and the actor stored almost everything.

**Why train Double DQN anyway.** Independent `û` misses complementarity. A change query pays only if both endpoints are stored and retrieved. A shift pays for dropping a key that `û`, fit on a mixture, still thinks is useful. Those are the decisions a one-step regressor can get wrong and a Q-function over `(arrival, victim)` can get right. The experiment is the comparison, not a commitment that the Q-function wins.

**Why the January 2026 Q-update is for retrieval.** Their `Q` is the expected reward of putting a memory into the prompt. In our environment that is "did this returned version participate in a correct answer." Updating it online, from the queries the episode actually asked, is cheap and does not require a second neural net. It does not decide admission. A high retrieval Q on a record that will never be asked again is exactly LFU's failure.

---

## 7. Recommended architecture

```text
arrival
  │
  ├─ structured suite: key and value are given
  └─ paraphrase suite: local extractor proposes key and value
          │
          ▼
   normalizer (deterministic)
     exact duplicate ──────────────► NOOP, confidence += 1
     same key, new value ──────────► close interval, append history
     new key or history that fits ─► candidate
          │
          ▼
   retention policy          ◄── online features only
     primary:  û(candidate) vs û(residents), W-TinyLFU window
     challenger: dueling Double DQN, actions NOOP or REPLACE i
          │
          ▼
   keyed store, at most C versions
          │
          ▼
   query ──► recall by key (embedding recall only on the paraphrase suite)
          ──► rerank the recalled set by retrieval Q
          ──► return at most K
          ──► r = 1 if the value-and-time answer is covered, else 0
                │
                ├─ updates retrieval Q of the returned versions
                └─ the retention learner sees r later, never the gold ids
```

### 7.1 Module interfaces

```text
Extractor.normalize(raw, t) -> Proposed(key, value, confidence) | Noise
Normalizer.apply(store, proposed, t) -> DecisionEvent
    kinds: duplicate | updated | candidate | rejected_by_capacity
RetentionPolicy.act(event, store) -> noop | replace(version_id)
Store:
    versions() -> list[Version]          # length <= C
    lookup(key) -> Chain | None
    write_update(key, value, t) -> None  # interval bookkeeping
    evict(version_id) -> None
Checker.correct(query, returned_versions) -> bool   # value and time
RetrievalRanker.retrieve(query, store) -> list[version_id]   # len <= K
```

The retention policy receives, for the candidate and each resident: key match flags, age, recency, usage, log usage, whether the version is the current head of its chain, how many versions of that key are stored, the frozen `û`, and the query-mix summary v2 already builds. It does not receive `t_to`, future query ids, gold ids, or `u`.

The retrieval ranker receives the query attribute (or the extractor's predicted attribute), the query kind if the suite reveals it, and each resident's key, value, interval relative to `t_query`, retrieval Q, and usage. On the four structured suites the query names the attribute, as v2 queries already do. Hiding the attribute would make the task a reading-comprehension test the project is not running.

### 7.2 What is frozen from v2

Imported, not copied and not edited: `generate_episode`, `Record`, `Query`, the seed-range constants, and the four suite names. The new checker is a new function. The v2 id checker remains importable so a compatibility column can be computed. PPO checkpoints are read only if a later comparison wants to quote the published table. They are not loaded into the new bank.

---

## 8. Reward and credit assignment

The training reward stays the one v2 uses.

- Query step: `r = 1` if the returned versions cover the value-and-time answer, else `0`.
- Fact step: `r = 0`.
- No storage price, no ignore bonus, no duplicate penalty, no stale penalty.

A stale current value is already incorrect for a current query. A duplicate write that changes nothing does not create a new gold value under the new checker, so it does not help later reward. An ignore bonus would reward the behaviour the last project wished the agent had shown, rather than the queries. That is the failure mode to avoid.

Logged, not optimized:

- writes, duplicate no-ops, updates, evictions
- occupancy and history versions stored
- absent miss versus stored-but-not-retrieved
- stale current answers
- change queries where one endpoint was stored and the other was not
- success before and after the shift point

**Credit.** For the supervised ranker there is no temporal-difference path. The label of a version is how many later queries name its `(key, value)` inside its interval, computed offline, with future ids stripped before the feature vector is built. The same whitelist tests v2 has should be ported and pointed at the new featurizer.

For the Double DQN challenger, the target is the 0/1 return with `γ = 0.99`. Replay stores fact decisions and the later query rewards in the same episode. The dueling baseline is the value of the bank; the advantage head is the value of evicting a particular resident. Prioritized replay is optional and only worth it if the uniform replay buffer shows that supersession transitions are rarely sampled. It is not part of the first training run.

Retrieval Q uses the Monte Carlo update from Zhang et al., applied only to versions that were returned:

```text
Q <- Q + α (r - Q)
```

with `α` fixed and reported (start at 0.1). A miss updates the returned versions down. A hit updates them up. Versions that were not returned are not updated. This Q is a retrieval feature. It is not an input to the primary retention ranker, or the two learners confound each other. An ablation can add it later.

---

## 9. Stronger baselines

All of these run on the new store, the new checker, and the same episodes as the learned policies. "Access" means the version was returned by the ranker.

| Baseline | Admission | Victim |
| --- | --- | --- |
| No memory | always no-op | — |
| FIFO | always admit | oldest `t_from` |
| LRU | always admit | least recently returned |
| LFU | always admit | lowest retrieval count |
| ARC | adaptive recency and frequency, with ghost lists of recently evicted keys (Megiddo and Modha, FAST 2003) | the list ARC selects |
| TinyLFU / W-TinyLFU | admit the arrival only if its estimated frequency exceeds the victim's; a small window cache gives new items a chance to accumulate a count (Einziger, Friedman, Manes) | LFU victim in the main cache |
| Utility W-TinyLFU | the same rule, with frozen `û` in place of frequency | minimum `û` |
| Greedy hindsight | offline. Reads future answer membership. Not a method to beat as a claim of learning | furthest next use, pair-aware for change queries |
| Perfect retrieval | retention method's bank, but a hit if the gold versions are stored | isolates the ranker |

ARC and TinyLFU are cache policies for page access, where a miss can reload the page. Here a rejected fact does not come back unless the generator restates it. The write-up has to say that. They are still the right traditional baselines, because v2's FIFO/LRU/LFU set is what PPO was already close to, and a self-tuning cache is the honest bar.

The greedy hindsight row is a ceiling under the budget, not an optimum of retrieval and retention together. Call it a heuristic.

v2 PPO is cited from the published table. It is not retrained on the new store. A number from the id-checker is not placed in the same column as a number from the value checker.

---

## 10. Experiments and ablations

### 10.1 Suites

The four v2 suites stay, generated by the untouched generator: stationary, rare-critical, supersession, randomized shift.

Additional suites, generated in v3 from the same schema so the checker can score them:

| Suite | What it adds |
| --- | --- |
| Paraphrase | Several surface forms per record. Policy does not see the attribute id. |
| Duplicate wording | Same value, different template. Tests the deterministic no-op once extraction is right. |
| Two attributes | "Learning Python" and "prefers Java" as different keys. Neither should delete the other. |
| Contradiction | Same key, new value. Interval must close. |
| Multi-update | Three or more values of one key. History depth greater than one. |
| History versus current | Queries name `t_ref` or "now." |
| Related, not redundant | Distinct keys that share a topic word. Embedding similarity is high. The store keeps both if capacity allows. |
| Irrelevant | Noise sentences with no key. |
| Interest shift | The existing shift suite, plus the paraphrase surface if that suite is active. |

The paraphrase suite is the only one that exercises the encoder. The others can be structured and still test the normalizer.

### 10.2 Ablations

Same episodes, same `C`, same `K`, same retrieval rule inside a comparison.

| Tag | System | Question it answers |
| --- | --- | --- |
| A | Published v2 PPO, id checker, slot bank | Already answered. Not rerun. |
| B | v2 PPO plus semantic features | Not the plan. Stuffing embeddings into the slot policy repeats the utility-feature result: a small, mixed delta on a policy that does not use the key. Skip unless A–D are done and someone still wants it. |
| C | Dueling Double DQN on the keyed store | Does RL beat the ranker and the caches on the residual decisions? |
| D | Deterministic normalizer + utility W-TinyLFU, no RL | How much of the gain is bookkeeping and a direct utility label? |

D before C. If D closes most of the gap to the hindsight heuristic on stationary, rare-critical, and shift, the RL claim is confined to supersession pairs and the shift window. That is a successful project.

Further ablations, each changing one thing:

- Normalizer off (every arrival is a candidate, v2-style) versus on. This is the measurement of semantic bookkeeping.
- Value checker versus id checker, same store. Shows how much of v2's difficulty was id churn.
- Retrieval: key match only, key match plus Q, v2 ranker loaded as a black box.
- `û` removed from the W-TinyLFU rule, frequency only.
- History append off (update overwrites and drops the old value). Supersession and historical queries only.

### 10.3 Protocol

Seed blocks stay disjoint and match v2's constants: development `0–99`, retention training `1000–1999`, utility fit `2000–4999`, utility validation `5000–5199`, retrieval-Q warmup may use `6000–8999`, test `50000–50029`. The point of 3.0 is to use the ranges v2 reserved and then did not fit.

Report means over 30 test episodes once the cell is frozen. A 10-seed prefix is a debug view. No significance language on three seeds. Paired differences use the per-seed gap, not a confidence interval copied from one arm.

Primary endpoint: mean query success under the value-and-time checker, at the pre-registered `(C, K)` chosen from the baseline grid. Secondary: absent-miss rate, one-endpoint change misses, stale current rate, occupancy, ignore/no-op rate, and shift-window success.

Do not optimize the write-up to beat the v2 table. The checkers differ. A large gain that disappears under the id checker is reported as a checker effect. A gain that remains under both is a retention effect.

---

## 11. Migration

Nothing in this section is authorization to start.

| Step | Where | Touches v1/v2? |
| --- | --- | --- |
| 1. Value-and-time checker and tests for duplicate, update, history, and "related but not the same key" | `memrl_v3/checker.py`, `tests/test_v3_checker.py` | Import only |
| 2. Keyed store and deterministic normalizer | `memrl_v3/store.py` | No |
| 3. Port FIFO, LRU, LFU, ARC, W-TinyLFU onto that store | `memrl_v3/baselines.py` | No |
| 4. Capacity and `K` grid for those baselines. Write `experiments/v3/results/`. Choose the pre-registered cell from this grid | `experiments/v3/sweep_capacity.py` | No |
| 5. Utility ranker on the full utility seed range. Freeze it. Run row D | `memrl_v3/utility.py` | No |
| 6. Retrieval Q and the perfect-retrieval column | `memrl_v3/retrieve.py` | No |
| 7. Dueling Double DQN challenger, one capacity, the pre-registered cell | `memrl_v3/ddqn.py` | No |
| 8. Paraphrase suite and the local extractor, only after rows D and C exist on the structured suites | `memrl_v3/text.py` | No |

v1 paths (`memrl/`, `experiments/train.py`, `tests/test_memrl.py`) and v2 paths (`memrl_v2/`, `experiments/v2/`) stay as they are. Checkpoints in `experiments/v2/results/` are not overwritten. The demo is out of scope until the table exists.

Exit tests before any training claim:

- A restatement does not increase occupancy and does not change the current value.
- A same-key update closes `t_to` and keeps the old version until an eviction.
- "Learning Python" and "prefers Java" remain two keys.
- The online feature builder has no field for future query ids, `u`, or `t_to`.
- Two calls with the same seed produce the same episode.
- A run refuses a test seed during training.

---

## 12. Risks, dependencies, compute

**Risks.**

1. The normalizer may be most of the gain. That is acceptable. It means v2 was spending capacity on id churn. The ablation that turns the normalizer off is what keeps the claim honest.
2. The Double DQN agent may tie or lose to utility W-TinyLFU. Report the loss. Do not add an ignore bonus to manufacture a different policy.
3. At `C = 16` the distinct answer-value set almost fits, and retention gets easy on stationary data. The pre-registered cell should be tight. The supersession suite, where history and current values compete, is the suite that stays hard.
4. Change queries at `K = 1` are unwinnable. Publishing a `K = 1` supersession number without saying that is a distorted comparison.
5. Extractor leakage on the paraphrase suite: passing the hidden attribute id to the policy. The feature whitelist test covers it.
6. ARC and TinyLFU assume a miss can be reloaded. Our arrival does not return. Their scores will look different from the papers. Say so.
7. Zhang et al. and Memory-R1 numbers are from LLM agent benchmarks with different rewards, budgets, and data. Nothing in those papers is evidence that this redesign will raise the v2 table.
8. A general relation graph, a second PPO, and an LLM memory manager are out of scope. Memory-R1's ADD/UPDATE/DELETE/NOOP set is the vocabulary this design borrows. Fine-tuning a 3B–14B model is the part it does not borrow.

**Dependencies.** PyTorch and NumPy, already used. ARC and TinyLFU are a few dozen lines, not a new library. `sentence-transformers` is optional and imported only by the paraphrase extractor. No SciPy requirement. No GPU. No network call at decision time.

**Compute, CPU, order-of-magnitude, from the v2 training shape rather than a new run.**

| Job | Expectation |
| --- | --- |
| Baseline grid, 5 capacities × 3 values of `K` × 8 policies × 30 seeds × 4 suites | Minutes. No learning. This is the first experimental artifact. |
| Utility fit on `2000–4999` | Tens of minutes. The v2 fit on four seeds was not the cost; the full range is still a small MLP. |
| Retrieval Q | No separate training loop beyond running episodes. |
| Dueling Double DQN, 1,000 episodes, one capacity | Same order as v2 PPO, which finished 1,000 episodes on CPU. Budget one to two hours. A second seed only if the first learns. |
| MiniLM encodings for the paraphrase suite | Cache once. Do not encode inside the DQN update. |

If the step loop is the cost, vectorize the featurizer before adding width, a second algorithm, or attention over residents. `C ≤ 64` does not need a transformer.

---

## Papers, and what is reusable

| Source | What it implements | Reuse | Do not reuse |
| --- | --- | --- | --- |
| Zhang et al., *MemRL*, arXiv:2601.03192, Jan 2026 (v2 Feb 2026). Code: `MemTensor/MemRL` | Intent–experience–utility triples. Recall by embedding similarity, rerank by a mix of similarity and Q. Runtime update `Q ← Q + α(r − Q)` on memories that entered the prompt. Frozen LLM. | The Q update for retrieval ranking. The separation between similarity and utility. | Their benchmarks, their λ, their claim of self-evolution, any admission policy. They do not run our stream. |
| Yan et al., *Memory-R1*, ACL 2026, arXiv:2508.19828 | PPO or GRPO fine-tunes an LLM memory manager with actions ADD, UPDATE, DELETE, NOOP, and a second agent that answers. Reward is answer correctness. Trained on 152 QA pairs. | The action vocabulary, and the warning that a similarity-triggered DELETE+ADD merges facts that should coexist (their two-dogs example). | LLM fine-tuning, GRPO on tokens, LoCoMo scores. |
| Moschella, Manduchi, Sener, *Learning to Evict from Key-Value Cache*, ICML 2026, arXiv:2602.10238 | Lightweight RL rankers, one per KV head, trained offline on generation traces. Reward is future attention preserved across budgets. | The ranking-by-future-utility idea, which is what the hindsight regressor already approximates. | The agents, the traces, the GPU setup, the RULER results. |
| Megiddo and Modha, *ARC*, FAST 2003 | Two LRU lists plus ghost entries, adaptive balance between recency and frequency. | A baseline implementation on our access stream. | Any claim that ARC's paging optimality properties hold when a fact cannot be reloaded. |
| Einziger, Friedman, Manes, *TinyLFU* | Approximate frequency filter in front of admission. W-TinyLFU adds a window. | The admission rule, with `û` or a count as the frequency. | Their cache hit rates on Zipf traces. |

Background that the v2 document already listed, still not a transfer claim: Bélády MIN (1966), Schulman et al. PPO (2017), Zaheer et al. Deep Sets (2017). MIN is a heuristic here for the same reason v2 stated: a fact ignored at arrival is gone, and a miss does not fetch it.

---

## Decision gate

Approve or send back. Implementation waits.

**Proposed, and not a defence of v2.** The centrepiece becomes a keyed temporal store with deterministic duplicate and same-key handling, a value-and-time checker, a utility ranker used as the retention policy, and a retrieval Q updated only on returned records. Dueling Double DQN is the challenger on the same interface. PPO over slots is retired as the agent. Embeddings are a paraphrase-suite measurement, not a default feature. `C = 8` is a grid point, not the design.

**Still unresolved until the baseline grid exists.** Which `C` is the pre-registered cell. Whether the normalizer, rather than any learner, moves success. Whether Double DQN beats utility W-TinyLFU on supersession pairs. Whether a local encoder recovers attributes well enough to justify the paraphrase suite in the graded table.

**Blocked until approval.** Creating `memrl_v3/`, training, new result files, and any edit under `memrl/`, `memrl_v2/`, or `experiments/v2/`.
