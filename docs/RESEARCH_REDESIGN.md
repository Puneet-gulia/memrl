# MemRL 2.0 Research Redesign

**Project:** MemRL: Learning What to Remember  
**Subtitle:** A Reinforcement-Learning Memory Manager for LLM Agents under a Memory Budget  
**Document role:** Architecture proposal for an RL course project. No MemRL 2.0 implementation is authorized until this revision is approved.  
**Date:** 30 October 2026. PPO-centred design approved in principle, then corrected the same day on seeds, GAE, utility labels, and ranker isolation. This is the decision-gate version.  
**Scope:** Inspection of MemRL 1.0, reproduction of its benchmark, and a PPO-centred design for MemRL 2.0. Implementation is not started.

MemRL 2.0 is a course project. The graded centrepiece is a PPO agent that decides what to retain and what to replace. A learned utility estimator supports that agent with features, and the same estimator defines a greedy baseline. It is not the policy. Retrieval stays a separate ranker. Sections 1–4 are the v1 inspection and are unchanged in substance. From §5 onward the decision-maker is PPO.

This document separates four kinds of claim:

| Tag | Meaning |
| --- | --- |
| **Verified** | Checked against the current source, a fresh run, or both. |
| **Audit claim** | Stated in `docs/FINAL_AUDIT.md` or `README.md`. Treated as a claim until reproduced. |
| **Hypothesis** | A reason to run an experiment. Not a result. |
| **Recommendation** | The design proposed for review before implementation. |

Background citations in §20 are a reading list, not a systematic review and not a novelty claim.

---

## 1. Existing system architecture

**Verified.** MemRL 1.0 is a Gymnasium control loop plus a separate demo stack. They do not share a memory representation.

```text
SyntheticStreamGenerator
        │  facts and queries (action-independent given the seed)
        ▼
InfoStreamEnv                         MemoryManager (demo / Streamlit)
  in-memory list of dicts               SQLite MemoryStore
  lexical + topic ranker                keyword search, optional MiniLM
  actions: IGNORE / STORE /             policy.decide_storage / decide_retrieval
           REPLACE-weakest /
           RETRIEVE_{0,1,3}
        │
        ▼
QLearningAgent (405-state table) or DQNAgent (MLP on the same 9-vector)
        │
        ▼
scalar reward from RewardConfig
```

### 1.1 Process model

An episode is 100 steps (`EnvironmentConfig.max_steps`). Each step is a fact with probability 0.6, otherwise a query. If no queryable fact exists yet, the environment emits a fact instead.

A fact is one of five topic templates (programming, food, travel, health, finance), a Zipf topic draw (`topic_skew = 1.5`), or an irrelevant sentence (`irrelevant_prob = 0.15`). With probability 0.1 a fact can supersede an older fact that used the same template slot. Ground-truth importance is the topic's Zipf weight plus `Uniform(-0.2, 0.3)`, clipped to `[0, 1]`. The agent observes a Gaussian-noised copy (`noise_level = 0.2`).

A query picks a topic, then a uniform non-superseded fact in that topic, and asks the template question. The required answer is that `fact_id`. The question text does not contain the slot value (`"What programming language does the user prefer?"` does not contain `"Python"`).

### 1.2 Observation

Nine numbers, then a 6-bit action mask (`memrl/environment/info_stream_env.py`):

| Index | Feature | On a fact | On a query |
| ---: | --- | --- | --- |
| 0 | Step type | 0 | 1 |
| 1 | Noisy importance | yes | always 0 |
| 2 | Recent topic frequency | yes | yes |
| 3 | Fraction of recent queries on this topic | yes | always 0 |
| 4 | Memory utilisation | yes | yes |
| 5 | Age of the single weakest item | yes | yes |
| 6 | Usage of that same weakest item | yes | yes |
| 7 | Best lexical/topic relevance | 0 | yes |
| 8 | Gap between best and second best | 0 | yes |

The table does not see item text, topic identity, the supersession link, the irrelevant flag, or any item except the weakest one. Supersession is computed inside the generator and stored on the fact object. It is not copied into the observation.

### 1.3 Actions

`REPLACE` does not choose a victim. The environment evicts by `eviction_policy`:

- `weakest` for Q-learning and the importance threshold: a fixed mix of noisy importance, usage, and recency.
- `fifo`, `lru`, `lfu` for those baselines.
- `oracle` for the foresight baseline, which writes the victim index through `_oracle_eviction_fn`.

Retrieval does not choose items either. The environment sorts the bank by topic match (0.6) plus token overlap (0.4) and returns the first \(k \in \{0, 1, 3\}\).

### 1.4 Reward

From `RewardConfig`, applied in `InfoStreamEnv.step`:

- Fact actions: immediate reward 0.
- Query hit (retrieved set intersects required ids): \(+10\).
- Query miss: \(-8\), whether or not the fact was ever stored.
- Retrieval: \(-0.1\) per returned item.
- Storage: \(-0.02\) per occupied slot per step, including query steps.

There is no reward for low utilisation.

### 1.5 Learning agent

`StateDiscretiser` builds 324 fact states (\(3^4 \times 2^2\)) and 81 query states (\(3^4\)), 405 states in total. The Q-table has \(405 \times 6 = 2430\) entries. Updates are one-step Q-learning with \(\alpha = 0.1\), \(\gamma = 0.95\), and \(\varepsilon\) decayed by 0.995 per episode from 1.0 down to 0.05.

Training (`experiments/train.py`) resets with `seed = episode` for episodes `0 .. N-1`. Action ties and exploration use unseeded `np.random`. The training loop never calls `numpy.random.seed`.

`DQNAgent` is a two-layer MLP of width 128 on the same 9-vector, with replay, a target network, and Huber loss. `experiments/evaluate.py` does not evaluate it.

### 1.6 What the reported "eight baselines" actually are

| Strategy | Admission | Victim | Retrieval | Capacity in the harness |
| --- | --- | --- | --- | --- |
| No Memory | always ignore | — | \(k=0\) | \(C\) |
| Random | uniform valid action | weakest, if it replaces | random valid \(k\) | \(C\) |
| Importance threshold | store if noisy importance \(\ge 0.5\) | weakest | always \(k=3\) | \(C\) |
| FIFO / LRU / LFU | always store | that policy | always \(k=3\) | \(C\) |
| Store Everything | always store | weakest only if the raised cap fills | always \(k=3\) | `max_steps` (100), not \(C\) |
| Oracle | store iff some future query names this `fact_id` | furthest next query, and only if the new fact is needed sooner | \(k=1\) if rank 0, else \(k=3\) if the id is in memory, else \(k=0\) | \(C\) |

The oracle pre-simulates the episode because the stream is a function of the seed, not of memory actions. That part of the construction is valid.

### 1.7 Demo stack

`MemoryManager.observe` calls `decide_storage`, which fills the observation with the constants `topic frequency = 0.3` and `query similarity = 0.3`. The Streamlit path therefore does not present the features the table was trained on. Embeddings are off unless `use_embeddings=True`. The Gym ranker never calls SQLite or sentence-transformers.

`MemoryStore.get_weakest` ranks by a different formula from `InfoStreamEnv._find_weakest_memory`. The SQL expression `usage_count / MAX(1, usage_count)` is 0 or 1, not a usage rate.

---

## 2. Existing implementation limitations

**Verified** unless marked otherwise.

1. **The agent cannot choose the memory operation that matters.** Under a full bank the useful decision is which resident to drop. Q-learning only chooses whether to drop the environment's weakest item. Under a query the useful decision is which items to read. Q-learning only chooses how many of the lexical prefix to read.

2. **The state aliases different facts.** Many facts share the same three importance bins, three frequency bins, and three similarity bins. The bank itself is summarized by utilisation plus two numbers about one victim. A 405-row table cannot represent "keep the allergy, drop the weather sentence."

3. **Most of those 405 states are not visited.** A uniform-valid-action policy for 2,000 episodes (200,000 steps) entered **174 of 405** states: 128 of 324 fact states and 46 of 81 query states. The audit's statement that every state is reachable and visited hundreds of times in a 3,000-episode run is **not supported** by this check. The weakest-item features are structurally biased toward low usage, so the high-usage bin of feature \(x_6\) is a poor Cartesian axis.

4. **Importance is not future utility.** Ground-truth importance is a noisy copy of the topic's Zipf weight. Inside a topic, the query target is uniform. Two programming facts can have the same importance and very different futures, and a low-frequency fact can still be the unique answer to a later query.

5. **The ranker cannot see the answer.** Slot values (`Python`, `Java`, `peanuts`) are not in the question. Same-topic memories receive almost the same score, and Python's stable sort then prefers earlier insertions. With \(k \le 3\), a correct resident outside the top three is a miss. Store Everything, which held every required fact, still missed **262 of 788** holdout queries for this reason (33%).

6. **Success is an id lookup.** `hit` is `retrieved_ids ∩ required_fact_ids`. A merged or rewritten memory with a new id scores as a failure even if it preserves the fact. Consolidation cannot be added on top of this scorer.

7. **Recall is a copy of success.** `EpisodeMetrics.retrieval_recall` returns `successful_queries / num_queries`, the same value as `task_success_rate`. Reported precision is a micro-average of relevant ids over returned ids. For policies that always take \(k=3\) and retrieve at most one relevant id, precision is approximately \(\text{success} / 3\). LFU's published precision 14.94% matches \(44.83 / 3\) to the printed precision. Precision is not an independent measure of ranking quality.

8. **The published Q-learning row is one unseeded sample.** See §3.

9. **The oracle is not an optimal solution of the stated objective.** See §3.4.

10. **The scalar reward does not make selectivity rational.** See §4. A miss costs 18 points relative to a hit (\(+10 - (-8)\)). One extra retrieved item costs 0.1. One slot held for the whole episode costs \(0.02 \times 100 = 2\). Under these weights, refusing a fact that will be asked once is a large loss.

11. **DQN, SQLite, and sentence-transformers are outside the benchmark path.** They do not explain the table in the README.

12. **`scripts/statistical_analysis.py` imports SciPy, which is not in `requirements.txt` or `pyproject.toml`.** The script also has no paired-difference confidence interval. It reports a per-strategy mean interval.

13. **Training-time evaluation reuses the final test seeds.** Every 100 episodes, `_evaluate` runs seeds `10000 .. 10019` and does not update the Q-table. That is not gradient leakage. It does mean the published test seeds were already used as a training dashboard. Hyperparameters in the repository are fixed constants, so this is a protocol defect rather than the cause of the loss to LFU.

---

## 3. Verified interpretation of previous experimental results

### 3.1 What was and was not in the repository

`experiments/results/` is gitignored. No `baseline_comparison.csv`, `paired_seeds_raw.csv`, or `q_table.npz` was present at inspection. The audit sentence "Verified in `baseline_comparison.csv`" cannot be checked from the committed tree.

The following were recomputed from the current source on 30 October 2026, with holdout seeds `10000 .. 10019`, \(C=10\), \(\sigma=0.2\), \(T=100\), and the default reward. Baseline means match the README and audit tables to the printed hundredth. The Q-learning row does not.

| Strategy | Reported reward | Recomputed reward | Recomputed success | Recomputed utilisation | Recomputed precision | Recomputed context cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No Memory | \(-315.20 \pm 36.17\) | \(-315.20 \pm 36.17\) | 0.00% | 0.00% | 0.00% | 0.00 |
| Random | \(-244.03 \pm 64.73\) | \(-244.03 \pm 64.73\) | 13.10% | 73.94% | 10.15% | 4.94 |
| Importance threshold (0.5) | \(-170.49 \pm 51.87\) | \(-170.49 \pm 51.87\) | 24.08% | 78.58% | 8.27% | 11.48 |
| MemRL Q-learning | \(-146.15 \pm 77.24\) | **\(-157.03 \pm 69.63\)** | **25.76%** | **74.73%** | **10.95%** | **9.59** |
| FIFO | \(-65.71 \pm 62.99\) | \(-65.71 \pm 62.99\) | 39.45% | 92.94% | 13.15% | 11.82 |
| LRU | \(-36.91 \pm 60.61\) | \(-36.91 \pm 60.61\) | 43.29% | 92.94% | 14.43% | 11.82 |
| LFU | \(-27.01 \pm 56.54\) | \(-27.01 \pm 56.54\) | 44.83% | 92.94% | 14.94% | 11.82 |
| Store Everything | \(+85.10 \pm 82.54\) | \(+85.10 \pm 82.54\) | 66.41% | 30.64% | 22.14% | 11.82 |
| Oracle | \(+228.91 \pm 65.05\) | \(+228.91 \pm 65.05\) | 80.33% | 89.64% | 47.01% | 6.76 |

The recomputed Q-agent was trained for 2,000 episodes, the default in `experiments/train.py`. Wall time was 7.4 seconds. Mean reward on the last 100 training episodes was \(-149.46\), not the audit's \(-117.65\). That audit figure is explicitly for a 3,000-episode run and was not reproduced here. Because exploration is unseeded, another 2,000-episode run will not hit \(-157.03\) either. The published \(-146.15\) is **audit claim, single sample, not recovered**.

The ordering that survives reproduction is:

\[
\text{Oracle} > \text{Store Everything (cap 100)} > \text{LFU} > \text{LRU} > \text{FIFO} > \text{Q-learning} \approx \text{threshold} > \text{Random} > \text{No Memory}.
\]

Q-learning remains well below FIFO. A 400-episode spot check at three NumPy seeds gave holdout means of \(-194.8\), \(-196.7\), and \(-157.5\) on seeds `10000 .. 10009`. Short training is noisy. It does not approach LFU.

### 3.2 Where the reward actually moves

Over the same 20 seeds there are 788 queries, 39.40 per episode. Decomposing the recomputed return:

\[
R \approx 10\, n_{\text{hit}} + (-8)\, n_{\text{miss}} + (-0.1)\, n_{\text{retrieved}} + \text{storage}.
\]

The context-cost column equals \(0.1 \times n_{\text{retrieved}}\) per episode, so the retrieval term is the negation of that column. The storage residual \(R - \text{query term} - \text{retrieval term}\) matches \(\text{utilisation} \times C \times 0.02 \times 100\) for the capacity-10 policies (LFU residual \(-18.59\)).

| Strategy | Query term | Retrieval term | Storage residual | Hits per episode |
| --- | ---: | ---: | ---: | ---: |
| No Memory | \(-315.20\) | 0.00 | 0.00 | 0.00 |
| Importance 0.5 | \(-143.30\) | \(-11.48\) | \(-15.72\) | 9.55 |
| Recomputed Q-learning | \(-132.50\) | \(-9.59\) | \(-14.95\) | 10.15 |
| FIFO | \(-35.30\) | \(-11.82\) | \(-18.59\) | 15.55 |
| LFU | \(+3.40\) | \(-11.82\) | \(-18.59\) | 17.70 |
| Oracle | \(+253.60\) | \(-6.76\) | \(-17.93\) | 31.60 |

LFU minus recomputed Q-learning is about \(+130\) reward. Roughly \(+136\) of that is extra hits. Q-learning saves about 2.2 points of retrieval cost and 3.6 points of storage. The README statement that MemRL "optimizes the multi-objective balance" is not supported by the objective the code optimizes. Lower context cost is real and is worth about two points. The task term dominates by two orders of magnitude.

FIFO, LRU, and LFU share utilisation 92.94% and context cost 11.82 because each of them stores at every fact step and retrieves 3 at every query step. Their rewards differ only in which ten items they keep. Identical utilisation is the expected measurement, not a remaining bug.

### 3.3 Misses are mostly absence, except when the bank gets large

| Strategy | Hits | Miss, fact absent | Miss, fact in memory but outside top 3 |
| --- | ---: | ---: | ---: |
| LFU | 354 (44.9%) | 389 (49.4%) | 45 (5.7%) |
| Oracle | 632 (80.2%) | 56 (7.1%) | 100 (12.7%) |
| Store Everything | 526 (66.8%) | 0 (0.0%) | 262 (33.2%) |
| Threshold 0.5 | 191 (24.2%) | 512 (65.0%) | 85 (10.8%) |

On this environment, LFU's problem is capacity. Store Everything's problem is the ranker. The oracle sits between them: foresight reduces pollution enough to raise top-3 hits, and it still leaves 56 queries whose fact was not kept and 100 queries whose fact was kept but ranked fourth or worse.

### 3.4 The oracle is a foresight heuristic inside a restricted interface

**Audit claim, rejected as stated:** "a true mathematical upper bound over all policies" and "proves mathematically."

What is true:

- The pre-simulation reads the same seed-determined stream the episode will see. Future query ids are not written into the agent observation. That is a legitimate offline controller.
- On these 20 seeds it scores \(+228.91\), above every other implemented policy, including unlimited Store Everything.

What is not true:

- Bélády's MIN rule is optimal for classical paging, where a miss can fetch the requested page. Here a fact can be admitted only when it arrives. A fact that is ignored is gone. The optimal offline policy for admission, replacement, storage cost, and retrieval cost is a dynamic program over subsets of the bank. It was not run. The project brief for 2.0 already says not to treat MIN as a solution of the full objective. The current code does not do so either.
- On a query, if the required id is in memory but not in the top three, the oracle still returns `RETRIEVE_3`, pays \(-0.3\), and misses. `RETRIEVE_0` is strictly better on that step. This happened on 100 of 788 queries. The unit test `test_oracle_belady_upper_bound` only checks that the oracle's return is positive and beats No Memory.
- A controller with the same bank as Store Everything and the ability to name the required id would have missed zero queries in this sample. The 80.33% figure is a ceiling of the lexical top-3 interface, not of the memory problem.

### 3.5 The threshold baseline is untuned, and the significance table is mislabeled

**Verified.** Sweeping the importance threshold on the same 20 seeds:

| Threshold | Mean reward |
| ---: | ---: |
| 0.1 | \(-115.51\) |
| 0.2 | \(-126.75\) |
| 0.3 | \(-142.30\) |
| 0.4 | \(-152.45\) |
| 0.5 (the published baseline) | \(-170.49\) |
| 0.6 | \(-191.59\) |
| 0.8 | \(-250.31\) |

A one-parameter threshold of 0.1 beats both the published Q-learning reward (\(-146.15\)) and the recomputed one (\(-157.03\)). It still loses to FIFO (\(-65.71\)). "Q-learning beats importance thresholding" is an artifact of the default 0.5. The audit's paired test against that default was already non-significant (\(p = 0.231\) in the audit; \(p = 0.44\) against the recomputed agent). The README omits the non-significance.

**Audit claim, rejected as labeled.** In §4 of the audit, the column "95% Confidence Interval" on the paired difference reuses each comparator's own mean interval. The arithmetic identity is

\[
1.96 \cdot s_{\mathrm{ddof}=0} / \sqrt{n-1}.
\]

For the oracle, \(1.96 \times 65.05 / \sqrt{19} = 29.25\). For No Memory, \(1.96 \times 36.17 / \sqrt{19} = 16.26\). Those are the numbers printed as \([{\pm}29.25]\) and \([{\pm}16.26]\) on the paired-difference rows. Section 2.1 of the audit prints the oracle as \(+228.91 \pm 29.25\), while §3 prints \(\pm 65.05\). The first is a confidence-interval half-width. The second is `np.std` with the default `ddof=0`, which is what `aggregate_metrics` uses. They are not two measurements.

Cohen's \(d\) in the audit has the sign of `(other − MemRL) / sd(difference)`, which is what `statistical_analysis.py` computes, while the row labels read "MemRL vs other" and the \(\Delta R\) column has the opposite sign. The published \(p\)-values for comparisons that include Q-learning cannot be recomputed: the per-seed Q-learning rewards were not committed, and a new training run produces a different agent.

### 3.6 Tests

**Verified.** `pytest tests/test_memrl.py` collects 59 tests and passes in 1.69 seconds. The README badge says 54. The source has 52 test functions, one of them parametrized over eight strategies, which collects as 59. The tests check masks, capacity, eviction identity, and that the oracle beats No Memory. They do not check the benchmark table.

### 3.7 Initial anomalies named in the audit

| Audit anomaly | Status after inspection |
| --- | --- |
| Oracle lost to Store Everything because the old oracle was a threshold | **Consistent with the current code history.** The current oracle is the foresight heuristic above, and on this sample it does outscore Store Everything. It is still not an optimality proof. |
| FIFO, LRU, and LFU were identical because `REPLACE` always called `_find_weakest_memory` | **Consistent with the current control flow.** Those three policies now dispatch different victims and their rewards differ. Shared utilisation and context cost are expected. |
| \(R / R_{\text{oracle}}\) inverted rankings while both were negative | **The current `evaluate.py` uses \((R - R_{\text{no memory}}) / (R_{\text{oracle}} - R_{\text{no memory}})\).** That fixes the sign bug. It still treats a non-optimal oracle as 1.0. |
| Evaluation seeds overlapped training seeds `0 .. 19` | **The current default is `10000 .. 10019`.** Training episodes use `0 .. N-1`. The overlap described in the audit is gone. The dashboard reuse in §2.13 remains. |
| 5,832 states, almost all unreachable | **The code now has 405 bins.** Unreachability remains: 174 of 405 states appeared under a random policy. |

---

## 4. Why the current Q-learning approach underperforms

The reproduced gap is not a mystery of optimisation noise. The agent is solving a different, easier-looking problem than LFU, and the environment pays it to be less selective than it learned to be.

**The policy it can represent is a coarse admission threshold plus a retrieval-budget switch.** Features available at a fact step are noisy topic popularity, recent query share, how full the bank is, and a summary of one weak resident. LFU's decision uses the usage count of every resident. That statistic is closer to the data-generating process: topics are Zipf, and within a topic targets are uniform, so items that have already been asked are in topics that will be asked again. Q-learning never observes that vector.

**Credit assignment cannot invent the missing features.** A stored fact is rewarded only when a later query hits, often tens of steps later. With \(\gamma = 0.95\), \(\gamma^{30} \approx 0.21\) and \(\gamma^{50} \approx 0.08\). One-step TD must carry that signal back through aliased states. The value of "store" in a bin is an average over popular facts, noise facts, and facts that will be superseded. The average favours caution. Caution is the wrong side of a reward that prices a miss at 18 and a full-episode slot at 2.

**The learned behaviour matches that prediction.** Recomputed Q-learning holds the bank at 75% and records 10.2 hits per episode. LFU holds it at 93% and records 17.7 hits. The Q-agent's lower context cost is the retrieval half of the same caution. Neither half is worth the missed hits.

**PPO or DQN on this same 9-vector will not fix it.** `DQNAgent` already exists and consumes `OBS_DIM = 9`. A larger network on a state that does not name items can memorize bin values. It cannot choose the allergy over the weather sentence. The course agent is still a reinforcement-learning policy. What changes is the state and the action: PPO sees every resident and chooses a slot. That design is §6 and §8. The utility estimate is a feature of each item, not a replacement for the action.

**Hypothesis, to be tested rather than assumed.** On a stationary Zipf stream, LFU is a strong statistic, and a greedy utility rule will sit near it. PPO has to beat them where frequency is the wrong rule: a rare fact that is asked once, a fact that supersedes a frequently used value, and a shift in which topic is hot. Those scenarios are in the training mixture and in the test table. A policy that wins only by storing more on the stationary stream has not learned a new memory policy. LFU already stores more.

---

## 5. Comparison of candidate algorithms

The decision the course agent has to learn is the keep-set. At each fact, choose a bank of size at most \(C\). At each query, a separate ranker reads at most \(K\) items. Future query ids are never inputs.

| Candidate | Fit to this project | Decision |
| --- | --- | --- |
| Tabular Q-learning on binned summaries | The v1 result. The action cannot name a slot, and the bins alias facts. | Keep as the v1 reference. Do not port the discretiser. |
| DQN on the v1 9-vector | Same non-identifying state. Already implemented and not in the v1 table. | Do not use it as the v2 agent. |
| PPO or DQN on the v1 9-vector | A new algorithm on the observation that already lost. | Reject. It would not show that the policy learned slot-level memory management. |
| Contextual bandit for admission | The label of a single fact is delayed, and evicting \(i\) changes later hits. A bandit that scores facts independently misses that externality. | Not the agent. |
| Greedy utility rule | Strong baseline and the source of features. Myopic given \(\hat{u}\). It does not adapt its threshold from return under a shift unless it is retrained. | Baseline, and the feature provider. Not the policy. |
| **PPO over a fixed-capacity slot array, categorical action per fact** | Delayed query reward, discrete slot choice, on-policy updates that stay stable on CPU, and a state that can include a changing interest mix. | **Primary agent.** |
| Hierarchical options or four memory layers | Extra MDP level. The course needs one learned keep/replace policy, not a stack of controllers. | Out of scope. |
| Recurrent policy | The bank is in the observation on every fact. Drift is a pair of attribute histograms. | Do not add an LSTM. |
| Lagrangian prices on storage and context | v1's prices were too small to matter next to a hit, and they invited a narrative about under-using the budget. | Hard masks for \(C\) and \(K\). Report cost. Do not train on it. |
| Exact dynamic programming | Feasible only for a toy horizon. | Check the offline heuristic on that toy. Not the agent. |

PPO is the algorithm for this course project because the learning problem has the shape PPO is built for, and the alternatives that were a better fit for a pure systems paper are now baselines.

**Delayed reward.** A fact action gets no immediate success signal. The return arrives when later queries are answered. PPO with GAE is the update used for that delay. Section 10.2 states the two weights separately: \(\gamma^{30} \approx 0.74\) discounts the reward in the return, and \((\gamma\lambda)^{30} \approx 0.16\) weights the TD residual 30 steps later. The second weight depends on the critic, so a larger \(\gamma\) does not by itself solve credit assignment. Slots in the state are what make the advantage of writing slot \(i\) distinguishable from the advantage of writing slot \(j\). v1 could not make that distinction.

**Discrete structured actions.** The action is a categorical choice over ignore and \(C\) slots. PPO's clipped surrogate is defined for that distribution. Invalid log-probabilities do not arise if every slot index exists for the whole episode, which is how §9 lays out the array.

**Variable contents, fixed tensors.** The bank grows and shrinks, but a course implementation needs a fixed network. Padding to \(C\) with an empty-slot flag, and pooling only occupied slots, gives a fixed input and a fixed action dimension. One policy is trained per capacity. Evaluating a \(C=8\) policy at \(C=16\) is not a result.

**Non-stationary query mix.** The observation carries a recent attribute histogram and a lifetime histogram. After a shift those two diverge. The policy is optimized on the episode return, including post-shift queries, and the training mixture contains shift episodes. A utility network frozen on an earlier behavior policy does not, by itself, change its ranking rule when the mix changes. That is the reason the policy, not the regressor, is the decision-maker. The regressor still helps: it is a feature the policy can use when it agrees with later return, and the ablation measures whether it does.

**Why not DQN as the centrepiece.** Slot actions make the Q-head a vector of size \(C+1\), which is feasible, but off-policy max over sparse delayed rewards is the less stable of the two for a short CPU run. v1 already showed a Q-style learner becoming too conservative. Clipped on-policy updates, an entropy bonus, and a value baseline are the practical controls. DQN remains a rejected alternative, not a required ablation.

**What PPO will not magically do.** It can converge to "always fill, then drop the least used slot," which is LFU. It can also lose to the greedy utility baseline if \(\hat{u}\) is already a good ranking and the policy gradient is noisy. Those outcomes are limitations in §19, not reasons to hand the action back to the regressor. The required table is PPO against LFU, LRU, FIFO, random, and the greedy utility controller, plus PPO trained with and without utility features.

---

## 6. Recommended architecture

**The agent is PPO.** It acts only when a fact arrives. It chooses whether to ignore that fact or to write it into a slot, evicting the occupant if the slot is full. Queries are answered by a separate ranker under budget \(K\). The ranker is not a PPO head.

The utility model is trained first, on hindsight labels, with the leakage whitelist from §12. Its outputs \(\hat{u}\) and \(\hat{d}\) are concatenated onto each item vector for the primary policy. A second policy is trained with those two coordinates removed. The greedy baseline ranks slots by \(\hat{u}\) and does not use PPO.

```mermaid
flowchart TB
  subgraph sim [Simulator]
    stream[Fact and query stream]
    hidden[Hindsight labels]
  end

  subgraph obs [Fact-step observation]
    slots[C slots: item features or empty]
    cand[Arriving fact]
    mix[Recent vs lifetime interest mix]
  end

  subgraph support [Support, not the policy]
    util[Utility estimator]
    rank[Retrieval ranker]
  end

  subgraph agent [Primary agent]
    enc[Shared slot encoder and pool]
    ppo[PPO actor and critic]
  end

  stream --> slots
  stream --> cand
  stream --> mix
  hidden -.->|training loss only| util
  slots --> util
  cand --> util
  util -->|u-hat and d-hat features| enc
  slots --> enc
  cand --> enc
  mix --> enc
  enc --> ppo
  ppo -->|ignore or write slot i| slots
  slots --> rank
  stream -->|query| rank
  rank -->|at most K items| score[Correct or not]
  score -->|delayed return| ppo
```

### 6.1 Who decides what

| Decision | Who | When |
| --- | --- | --- |
| Ignore the arrival, or write it into slot \(i\) | PPO | Fact step |
| Which value of a key survives when a new value arrives | PPO, by which slot it writes | Fact step, when the arrival's key is already resident |
| Which stored rows enter the prompt | Retrieval ranker, top \(K\), with abstention | Query step |
| How useful a row is likely to be later | Utility estimator | Feature only, plus the greedy baseline |

Writing into an occupied slot replaces that resident. Writing into an empty slot retains the arrival and keeps everyone else. Ignoring the arrival leaves the bank unchanged. If the arrival is an update of a key that already has a row, writing a different slot keeps both values, and writing the old slot overwrites it. That is the consolidation action, expressed as a slot choice so the course agent has one discrete head.

### 6.2 Retrieval stays out of the policy

Given the query and the bank, the success of a read is determined by whether the gold value is among the \(K\) returned rows. That does not depend on how the bank will be used after the query, except that a read updates usage counts the retention policy can see later. Those counts are features. They are not a reason to make retrieval a second PPO action. A joint head would also make the with/without-utility ablation impossible to read, because a gain could be a better prompt rather than a better keep-set.

The ranker is supervised from the stream log. A row is a positive training example for a query only when §7.3 puts that row in the query's gold answer set. Training rows come only from the ranker-training seed range in §14. The abstention threshold is chosen only on the ranker-validation range. One frozen checkpoint is then loaded by PPO with utility features, PPO without utility features, LFU, LRU, FIFO, random, and the greedy utility controller. Those seven methods differ in the bank, not in the ranker. A lexical ranker, or any retrained ranker, is a separate table and is not mixed into the primary retention comparison.

### 6.3 Utility stays out of the action

The estimator predicts remaining useful queries \(\hat{u}\) and steps until next use \(\hat{d}\). The primary PPO observation includes both, normalized, on the candidate and on every occupied slot. The policy may ignore them. The ablation policy never receives them and is a separately initialized run, not the primary network with those inputs set to zero at test time.

The greedy utility controller, used only as a baseline, admits if \(\hat{u} > 0\) and a slot is empty, and otherwise replaces \(\arg\min_i \hat{u}_i\) when the candidate scores higher. Ties break toward smaller \(\hat{d}\). It is the "learned utility without RL" system from the earlier draft, demoted to a baseline on purpose. If PPO cannot beat it, the report says so.

### 6.4 Demo path

`MemoryManager` and the Ollama provider stay a demo, after the policy exists. The demo calls the trained actor. It does not call a language model during PPO updates.

---

## 7. Mathematical problem formulation

### 7.1 Process

An episode is a horizon of \(T\) events and a seed. The simulator draws facts and queries without looking at the bank. That is what makes hindsight labels for the utility model valid, and it matches a user who asks whether or not the assistant stored the fact.

\(M_t\) is the bank at event \(t\), stored in an array of \(C\) slots. A slot is empty or holds one record. \(|M_t|\) is the number of occupied slots.

The PPO policy \(\pi_\theta\) acts only at fact events. The action \(a_t \in \{0, 1, \ldots, C\}\) means ignore when \(a_t = 0\), and write the arrival into slot \(a_t - 1\) otherwise. The next bank differs by at most that write.

At a query event the ranker chooses \(R_t \subseteq M_t\) with \(|R_t| \le K\). The answer is correct when some returned record carries the gold value of that query at the queried time. Gold is the structured value, not a raw `fact_id`, so an overwritten current value and a retained previous value can be scored separately.

### 7.2 Objective

The course objective, at a fixed budget pair \((C, K)\), is

\[
\max_{\theta} \; \mathbb{E}_{\pi_\theta}\!\left[\sum_{t=1}^{T} \mathbf{1}\{e_t \text{ is a query}\} \, \mathbf{1}\{\mathrm{correct}(q_t, R_t)\}\right].
\]

The constraints \(|M_t| \le C\) and \(|R_t| \le K\) are enforced by the slot array and the ranker. An empty bank scores zero. Nothing in the objective rewards emptiness.

Reported beside success, and not optimized directly: mean occupancy, mean \(|R_t|\), stale-answer rate, in-memory-but-not-retrieved rate, and success in a window before and after an interest shift.

The v1 scalar \(10 \cdot \mathrm{hit} - 8 \cdot \mathrm{miss} - 0.1|R| - 0.02|M|\) is logged on the v1 sanity run only. PPO is not trained on it.

### 7.3 Utility target

Labels are built offline from the structured stream. They count a fact only when that fact is a correct answer at the query's own timestamp. Future query ids and timestamps are deleted before any online feature vector is built. PPO, in the with-utility run, sees only the estimator's outputs \(\hat{u}\) and \(\hat{d}\).

Each record \(f\) has a key \((\mathrm{entity}, \mathrm{attribute})\), a value, and a validity interval \([t_{\mathrm{from}}(f), t_{\mathrm{to}}(f))\). \(t_{\mathrm{from}}\) is the arrival time. \(t_{\mathrm{to}}\) is the supersession time if a later record replaces the value, the end of a temporary event if one is set, or \(T+1\) if the record stays current. A superseded record remains in the log for labeling even if the policy never stored it.

A query \(q\) at time \(t_q\) has one of three kinds. Its gold answer set \(\mathrm{Answers}(q)\) is:

| Kind | What it asks | Which records are answers |
| --- | --- | --- |
| Current value | Value of key \(k\) at \(t_q\) | The unique record of \(k\) with \(t_{\mathrm{from}} \le t_q < t_{\mathrm{to}}\) |
| Historical value | Value of key \(k\) at a reference time \(t_{\mathrm{ref}} \le t_q\) | The record of \(k\) with \(t_{\mathrm{from}} \le t_{\mathrm{ref}} < t_{\mathrm{to}}\). A superseded record qualifies when \(t_{\mathrm{ref}}\) falls inside its interval. |
| Change detection | The latest supersession of key \(k\) at or before \(t_q\) | The old endpoint and the new endpoint of that supersession, and no earlier value of the same key. |

A current-value query after supersession does not include the old record. A historical query does, when the reference time is inside the old interval. A change-detection query credits both endpoints of the change it names, and it does not credit a record merely because that record was once the current value.

For a fact that arrives at \(t\),

\[
\mathcal{T}(f) = \{t_q > t : f \in \mathrm{Answers}(q_{t_q})\},
\]

\[
u(f) = |\mathcal{T}(f)|, \qquad d(f) = \min \mathcal{T}(f) - t,
\]

with \(d(f) = T\) when \(\mathcal{T}(f)\) is empty. The estimator \(f_\phi\) is trained by squared error on features available at \(t\). \(\mathcal{T}(f)\), \(\mathrm{Answers}(q)\), and the raw timestamps of future queries are not inputs. The offline heuristic may read \(\mathcal{T}(f)\). The task checker in §7.1 uses the same \(\mathrm{Answers}(q)\) definition, so a retrieved stale value scores 0 on a current-value query and can score 1 on a historical query.

Blocking tests, run on a hand-built stream rather than a random seed:

- After a supersession, the old record's \(u\) does not count later current-value queries.
- The old record's \(u\) does count a historical query whose \(t_{\mathrm{ref}}\) lies in its validity interval.
- A change-detection query counts both endpoints and does not count an earlier value of the same key.
- The online feature builder, called on the same stream, has no field for future query ids, future timestamps, \(u\), or \(d\).

### 7.4 Identifiability

A rare fact with no observable difference from noise cannot be preferred to noise before it is queried. Scenarios put that difference in the record, as an attribute or a kind the text would actually expose, and then noise it at a reported rate. Otherwise a win is a leaked label.

---

## 8. State and observation representation

PPO never sees the v1 9-vector and never sees a bin index.

### 8.1 Slot array

For a training run at capacity \(C\), the fact-step tensor is fixed:

\[
X \in \mathbb{R}^{C \times F}, \qquad m \in \{0, 1\}^{C}.
\]

Row \(i\) is a feature vector of the resident in slot \(i\), or zeros if \(m_i = 0\). \(m_i = 0\) marks an empty slot. Occupied rows use the item features below. The candidate is a separate vector \(c \in \mathbb{R}^{F}\) with the same layout, always "occupied."

Item features, in a fixed order, with a whitelist test:

- Learned embeddings of entity and attribute ids. The vocabulary is the simulator schema.
- A hashed value id, so two values of one attribute are different coordinates.
- Kind: stable, transient, noise, redundant, update, critical. The generator writes kind because the utterance exposes it. A documented noise rate can hide it.
- Noisy importance.
- Age, recency, usage count, log usage.
- Flags: empty, shares `(entity, attribute)` with the candidate, shares the full triple, is an older value of a key that also has a newer row.
- In the with-utility run only: \(\hat{u}\) and \(\hat{d}/T\).

### 8.2 Episode summary

A fixed vector \(g\):

- Occupancy \(|M|/C\), step fraction \(t/T\), and the budget \(K\).
- Histogram of query attributes over the last 20 queries.
- Histogram of query attributes over the episode so far.
- Their difference, which is the shift signal the policy can act on.

### 8.3 Encoder

A shared MLP maps each occupied slot, conditioned on the candidate and on \(g\), to a hidden vector \(h_i\). Empty slots are not pooled. The pool is the mean of \(h_i\) over occupied slots, or a learned empty-bank vector when the bank is empty. The actor and critic consume the pool, the candidate encoding, and \(g\).

Slot \(i\)'s replace-logit is a linear function of \(h_i\), so the logit for writing slot \(i\) depends on what is in slot \(i\). The ignore-logit is a linear function of the pool, the candidate, and \(g\). This is a Deep Set with a per-slot action head. It stays valid if residents move between slot indices only when the policy writes them. The implementation must not reorder slots under the policy between actions. Stable slot ids are part of the state.

Attention over slots is not in the first build. \(C \le 16\) and a mean pool is enough to see whether PPO learns. Attention is an optional later swap of the pool, not a second agent.

### 8.4 Variable-sized banks

The bank's cardinality changes. The tensor's shape does not.

- Capacity \(C\) is chosen for the run and allocated up front.
- Arrival into an empty slot increases occupancy by one.
- Arrival into an occupied slot keeps occupancy the same and changes the resident.
- Ignore keeps occupancy the same.
- The pool uses \(m\) so empty rows contribute neither to the mean nor, through \(h_i\), to a misleading logit. The logit for an empty slot is still computed, from a learned empty embedding concatenated with the candidate, because filling that slot is a legal action.
- A run at a different \(C\) is a different action dimension and a new training run. The evaluation grid trains or at least reports the matched \(C\), and the pre-registered comparison is at one published \(C\) (default 8) so the course has a single primary policy.

---

## 9. Action-space design

At a fact step the action set has size \(C + 1\):

| Index | Effect |
| ---: | --- |
| 0 | Ignore the arrival. |
| \(i+1\) for \(i = 0 \ldots C-1\) | Write the arrival into slot \(i\). If the slot was empty, this retains the arrival. If it was occupied, this replaces that resident. |

Every index is legal at every fact step. No action mask is required. The empty flag in the row tells the policy which writes are fills and which are evictions. Replacing an occupied slot while an empty slot exists is legal and usually wasteful. The return teaches that, and the entropy term keeps the alternative visible early in training.

Same-key updates use this same head:

- Write the slot that holds the old value: overwrite.
- Write a different empty slot: keep both, using one more slot.
- Ignore: keep the old value and drop the new one.

No `MERGE_TEXT`, no `MOVE_TO_LONG_TERM`, and no retrieval index. Query steps do not sample \(\pi_\theta\).

The ranker's action is top \(K\) by its score, or the empty set if the best score is below a threshold fit only on the ranker-validation seeds in §14. Primary budgets are \(K \in \{1, 2, 4\}\) with the pre-registered cell at \(K = 2\). The v1 set \(\{0, 1, 3\}\) is used only when a method is run on the unmodified v1 environment.

---

## 10. Reward and constraint formulation

### 10.1 Step reward

For a query event,

\[
r_t = \mathbf{1}\{\mathrm{correct}(q_t, R_t)\}.
\]

For a fact event, \(r_t = 0\). There is no storage bonus, no bonus for low occupancy, and no shaping on ignore versus write.

Hard constraints do the budgeting. A write cannot create slot \(C\). The ranker cannot return more than \(K\) rows.

### 10.2 Return and GAE

The trajectory the optimizer sees is the full event sequence, not only fact steps. Query steps are included so the value function observes the bank that is about to be asked. They are dropped from the actor loss, because the ranker chose \(R_t\) and \(\pi_\theta\) did not.

Discount and GAE are different weights. With \(\gamma = 0.99\), a reward 30 events after a write still carries

\[
\gamma^{30} = 0.99^{30} \approx 0.74
\]

inside a Monte Carlo return. That is larger than v1's \(0.95^{30} \approx 0.21\). It is the weight on the reward in the return. It is not the weight GAE puts on a distant temporal-difference error.

GAE writes the advantage at event \(t\) as a discounted sum of TD residuals:

\[
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t), \qquad
\hat{A}_t = \sum_{l=0}^{T-t-1} (\gamma \lambda)^l \, \delta_{t+l},
\]

with \(\lambda = 0.95\) and \(V(s_T) = 0\) because the episode ends at \(T\). The coefficient on the residual 30 steps later is the trace weight

\[
(\gamma \lambda)^{30} = (0.99 \times 0.95)^{30} = 0.9405^{30} \approx 0.16.
\]

That number multiplies \(\delta_{t+30}\), not the raw reward. \(\delta_{t+30}\) itself contains \(r_{t+30}\) and a bootstrap \(\gamma V(s_{t+31})\). Intermediate residuals, each bootstrapped by the critic, make up the rest of \(\hat{A}_t\). Raising \(\gamma\) lengthens the return. It does not by itself carry credit back 30 steps, because \(\lambda < 1\) tapers the trace and because a bad critic makes those bootstraps point the wrong way. If \(V\) is still near 0, GAE collapses toward a heavily trace-decayed Monte Carlo signal and a hit at lag 30 is almost invisible to the write that enabled it.

Diagnostics, logged every update and inspected before any success claim:

- Training success and dev-slice success (episode seeds 0, 1, and 2 only) against update number.
- Value loss and explained variance of the return. Explained variance is \(1 - \mathrm{Var}(G_t - V_t) / \mathrm{Var}(G_t)\) on the batch.
- Mean \(|V|\) on fact steps and on query steps. A critic that stays near 0 on query steps is not representing the bank.
- On the dev slice, advantage magnitude binned by the delay between a write and the next query that record could answer. Growth only in the short-delay bins means the trace is not teaching long retention.
- A flat success curve together with a flat value loss means query rewards are missing from the trajectory. A falling value loss with success stuck at the random-policy rate means the critic is fitting something the actor is not using, which is checked against the entropy and the action histogram in §19.

Advantages are normalized inside each update batch. The actor loss is the clipped PPO surrogate on fact steps only, plus an entropy bonus. The critic loss is squared error on every event, fact and query, so the value of a bank is trained on the steps where success is observed.

### 10.3 What this reward is for

It matches §7.2. A policy that stores nothing receives no penalty beyond missing every query. A policy that fills the bank with noise receives no storage penalty either. It loses because those slots are then missing when a query arrives. That is the pressure v1's small storage price failed to organize, and it is applied equally to PPO, LFU, and the greedy utility baseline.

Stale answers and contradictions are logged. They are not extra hand-tuned penalties in the primary return. A stale current value is simply not correct for a current-value query, so it already scores 0.

---

## 11. Memory representation

A resident is one slot:

| Field | Role |
| --- | --- |
| `slot` | Stable index in \(0 \ldots C-1\). Not reordered by the environment. |
| `memory_id` | Log id |
| `entity`, `attribute`, `value` | The fact the checker reads |
| `text` | Surface form for the demo |
| `time_added`, `time_valid_from`, `time_valid_to` | Age and temporary facts |
| `kind` | stable, transient, noise, redundant, update, critical |
| `supersedes` | Previous id when this row is an update |
| `usage_count`, `last_accessed` | Updated only when the ranker returns the row |
| `embedding` | Unused by the primary policy. Optional demo ablation. |

The training bank is a Python list of length \(C\). SQLite stays the demo store.

Redundant rows with the same `(entity, attribute, value)` can be collapsed by the environment before the observation is built, keeping one slot and recording the other id in `source_ids`. That collapse is deterministic bookkeeping, not a learned merge and not an LLM rewrite. The learned choice is whether a new value overwrites the slot or occupies another one.

---

## 12. Utility estimation approach

The estimator is a support model. It is fit before PPO and then frozen for the primary with-utility run.

**Model.** One hidden layer, width 64, two outputs. Input: the item vector without \(\hat{u}\) and \(\hat{d}\), concatenated with the pooled bank and \(g\). The pool used here is a stop-gradient summary from raw features, not from the PPO encoder, so the estimator does not depend on an untrained actor.

**Data.** Behavior episodes are LFU, FIFO, and random admission on the utility-training seed range in §14, using the training scenario mixture, including shifts. For every fact in those streams, including facts the behavior policy ignored, the label is \((u, d)\) from §7.3. Ignored facts still have labels because queries do not depend on the bank. Test episodes are not in this set.

**Loss.** Squared error on \(u\) and on \(d/T\). Noise facts have \(u = 0\). Resample \(u > 0\) at a fixed, reported rate if the fit collapses to the zero predictor.

**Optimiser.** Adam on CPU. Early stop uses only the utility-validation seed range. That range is disjoint from ranker training, ranker validation, and the held-out test range.

**Whitelist.** Legal online inputs are the features in §8 except \(\hat{u}\) and \(\hat{d}\) themselves. Illegal online: future query ids, future timestamps, \(\mathrm{Answers}(q)\), gold \(u\), gold \(d\), and any oracle victim. The label builder may read the structured ground truth. The online featurizer may not. They share one whitelist, and a test fails if the online schema gains a field. A second test runs the four cases at the end of §7.3. A third test checks that PPO's observation builder does not read the label tensors.

**How PPO uses it.** After the estimator is frozen, each fact step concatenates its outputs onto the candidate and onto occupied slots. The without-utility policy is trained for the same number of episodes, with the same seeds for the environment, and with those coordinates absent from \(F\).

**How the baseline uses it.** The greedy controller in §6.3 reads the same frozen outputs and applies the threshold rule. It is not updated during PPO training. Refitting the estimator on PPO rollouts would confound the ablation and is out of the primary run.

**Check that it is not a copy of importance.** On the rare-critical and supersession validation episodes, rank correlation of \(\hat{u}\) with noisy importance should be reported. If they match, the feature will not help PPO where the hypothesis says it should.

---

## 13. Environment modifications

v1 `InfoStreamEnv` is not edited. v2 is a new environment. It keeps seed-determined streams, a Zipf regime, noisy importance, hard caps, and queries that do not depend on the bank.

Every scenario randomizes which attribute id is hot, so a policy cannot memorize "index 0 is programming."

| # | Scenario | Frequency policies | What PPO is trained to handle |
| --- | --- | --- | --- |
| 1 | Stationary interests | LFU is strong | Match it. A large loss is a regression. |
| 2 | Changing interests | Keeps the old hot attribute | Replace it after the histograms diverge |
| 3 | Rare but critical | Drops the item for lack of counts | Keep it when kind or attribute says it will matter |
| 4 | Redundant facts | Fills slots with copies | Leave copies collapsed and use the slot for something else |
| 5 | Contradictory values | No notion of conflict | Prefer the value the query's time requires |
| 6 | Supersession | Keeps a high-count stale value | Overwrite, or keep the old slot only if history queries pay for it |
| 7 | Temporary events | Treats them as durable | Stop treating them as answers after `time_valid_to` |
| 8 | Unpredictable queries | Fine if the marginals match a trained regime | Do not depend on a fixed template order |
| 9 | Several topic distributions | Tuned to one Zipf exponent | Report more than one exponent |
| 10 | Randomized hot-topic shift | Same failure as scenario 2 | The pre-registered shift cell |

Scenario 10 protocol:

- Training episodes draw the hot attribute from a set \(A\), and half of them switch at a random interior step to another attribute.
- Test episodes use a disjoint set \(B\), or a switch at a step not used as a tuning knob.
- The Java-to-Python story is one named instance: `primary_language` moves, while a stable fact such as explanation preference stays in the gold set.
- Metrics: success before the switch, success after, steps until post-shift success reaches 90% of its eventual window mean, fraction of pre-shift language facts still stored, fraction of stable facts still stored.

The training mixture is scenarios 1, 3, 6, and 10, in equal episode shares. The other scenarios are available for supplementary runs. A policy trained only on scenario 1 is not the submitted agent.

Default horizon \(T = 200\). The toy configuration \(T = 16\), \(C = 3\) exists for the dynamic program only.

The default checker uses \(\mathrm{Answers}(q)\) from §7.3. The default ranker is the one frozen checkpoint from §14. The v1 lexical ranker is an ablation with its own table. It is not swapped into the primary retention comparison.

---

## 14. Experimental methodology

**Randomness.** `random`, NumPy, and PyTorch are seeded at the start of every run. The environment seed is the episode seed. A policy-initialization seed is stored in the run config and is not reused as an episode seed.

**Episode-seed ranges.** These blocks do not overlap. v1's `10000 .. 10019` is not reused.

| Range | Role |
| --- | --- |
| `0 .. 99` | Development, debugging, and smoke. Includes the three-episode dev slice `0, 1, 2`. Never a published comparison. |
| `1000 .. 1999` | PPO training episodes. The with-utility and without-utility runs use this same list. |
| `2000 .. 4999` | Utility-label behavior rollouts (LFU, FIFO, random). |
| `5000 .. 5199` | Utility validation and early stopping only. |
| `6000 .. 8999` | Retrieval-ranker training episodes only. |
| `9000 .. 9199` | Ranker validation and abstention-threshold tuning only. |
| `50000 .. 50029` | Held-out test. Nothing in training, early stopping, or threshold tuning reads these streams. |

**How many test episodes to report.**

| Tier | Episodes | What may be said |
| --- | --- | --- |
| Development | 3, from `0, 1, 2` | Curves and crash checks. No interval presented as a result, no significance language, no Cohen's \(d\). |
| Minimum final comparison | 10, `50000 .. 50009`, when 30 do not fit | Means and paired intervals, labeled as a limited comparison. |
| Ideal evaluation | 30, `50000 .. 50029` | The pre-registered inferential report: paired \(t\), Wilcoxon, and Cohen's \(d = \mathrm{mean}(R_a - R_b) / s_{a-b}\) with \(a\) and \(b\) named. |

The 10-seed list is the prefix of the 30-seed list, so a later ideal run extends the same table. The published file states which tier was run. Three seeds are not a final comparison and are not a basis for a statistical claim.

**Primary endpoint.** Mean task success at matched \((C, K)\), on the tier above. The pre-registered cell is \(C = 8\), \(K = 2\), importance noise \(\sigma = 0.2\), on four suites: stationary, rare-critical, supersession, and randomized shift. Intervals are on the paired difference, not a per-arm interval copied into the difference column. The ranker checkpoint hash is recorded on every row of the primary table and is identical across PPO with utility features, PPO without them, LFU, LRU, FIFO, random, and greedy utility.

**Required ablation.** At the same cell, PPO with utility features versus PPO without them, paired by test seed. Same architecture family, same episode budget, same frozen ranker.

**Also log.** Absent-miss rate, stored-but-not-retrieved rate, stale-answer rate, mean occupancy, mean \(|R|\), shift-window metrics, the learning curve of train success, and the fraction of fact actions that match LFU's victim and the greedy utility victim. The last two stop a cloned cache policy from being described as a new strategy.

**Do not use** \((R - R_{\text{no memory}}) / (R_{\text{offline}} - R_{\text{no memory}})\) as a score.

**Supplementary grid,** after the pre-registered cell exists: \(C \in \{4, 8, 16\}\) as separate training runs, \(K \in \{1, 2, 4\}\) with the ranker only (no retrain), \(\sigma \in \{0, 0.2, 0.5\}\).

**Artifacts.** Per-seed rows go under `experiments/v2/` and are not gitignored. The run config, including seeds and the episode budget, is saved next to the checkpoint. v1 gitignored its results, which is why the Q-learning row could not be replayed.

**v1 sanity run.** Take the trained \(C\)-matched policy's slot rule only as far as v1 allows: the written slot has to be interpreted through v1's single `REPLACE` victim if the action spaces differ, so this run is a system check, not a claim of the same action space. Expected outcome on stationary v1: PPO does not need to beat LFU by a wide margin. A large v1 win is inspected for leakage before it is reported as learning.

---

## 15. Baselines

All of these use the same \(C\), the same \(K\), and the same frozen ranker as PPO, except where the row says otherwise.

| # | Method | Role |
| --- | --- | --- |
| 1 | No memory | Floor |
| 2 | Random ignore / random slot | Floor for "any learning" |
| 3 | FIFO | Cache baseline |
| 4 | LRU | Cache baseline |
| 5 | LFU | The stationary bar |
| 6 | Greedy utility controller | The non-RL use of the same estimator PPO sees as features |
| 7 | PPO without utility features | Ablation |
| 8 | **PPO with utility features** | **Primary agent** |
| 9 | Offline next-use heuristic | Reads \(\mathcal{T}(f)\). Labeled heuristic, not optimal. Two retrievers: the shared ranker, and perfect selection of a gold row if one is stored. |
| 10 | Store Everything, uncapped | Separate column |
| 11 | Exact DP | Toy \(T\), \(C\) only, under the 0/1 objective |

Importance threshold, with the cutoff fit on the utility-validation seeds `5000 .. 5199` and never on the test range, stays available as a cheap extra row because v1's published threshold was untuned. It is not required for the course claim. v1 Q-learning is cited from §3. It is not retrained as a v2 competitor on the new action space.

---

## 16. Ablation plan

Each row is a paired comparison on the four pre-registered suites.

| Comparison | What changes | What a drop means |
| --- | --- | --- |
| PPO with utility vs PPO without | Presence of \(\hat{u}, \hat{d}\) | The estimator helped the policy, or it did not |
| PPO with utility vs LFU | The keep rule, same ranker | The policy beat frequency, or it did not |
| PPO with utility vs greedy utility | Learned action vs the threshold on the same scores | The policy used the features in a way the greedy rule does not, or it did not |
| PPO with utility vs FIFO and LRU | Same | Placement against the other caches |
| PPO without utility vs LFU | Features the cache already uses, approximately | Whether the set-valued policy alone, with usage and recency in the state, learns a cache rule |
| Drop value and attribute embeddings | Both PPO variants, if time allows one feature ablation | The policy was using content |
| Drop the two histograms | Shift suite only | Adaptation was the mix features, or it was not |
| Shared learned ranker vs v1 lexical ranker | Retention fixed. Ranker retrained or swapped only in this row, on ranker-training seeds, never on test seeds | A separate table. A gain here is retrieval, and it is not added to the primary retention comparison |
| Always overwrite the same key vs letting PPO choose the slot | Supersession and history queries | The slot choice was load-bearing |

A lifetime-slot quota is not part of the agent. If the shift suite shows stable facts evicted while transient facts dominate usage, that result is reported. It is not patched with a second controller inside the course build.

---

## 17. Computational requirements

Measured while inspecting v1, Python 3.11, CPU:

| Job | Time |
| --- | --- |
| Eight v1 strategies, 20 episodes | 0.47 s |
| Q-learning, 2,000 episodes | 7.4 s |
| v1 unit tests | 1.69 s |

v2's Python environment loop is the same order. The extra cost is the PPO forward and the update.

**Course budget, set so a laptop can finish.**

| Piece | Setting |
| --- | --- |
| Capacity and horizon | \(C = 8\), \(T = 200\), \(K = 2\) |
| Item hidden size | 64 |
| Utility fit | A few thousand behavior episodes, CPU, minutes |
| PPO rollout | 8 episodes per update |
| PPO epochs, minibatch, learning rate | 4 epochs, minibatch 256, Adam \(3 \times 10^{-4}\) |
| Clip, entropy, value coefficients | \(0.2\), \(0.01\), \(0.5\) |
| Gradient clip | 0.5 |
| Episode budget | 1,000 training episodes per policy, seeds `1000 .. 1999` |
| Development initialization | 3 PyTorch seeds, scored only on episode seeds `0, 1, 2` |
| Submitted policies | 1 initialization seed for PPO with utility features and 1 for PPO without, unless extra overnight runs add replicates. Replicates are not a substitute for test episodes. |
| Test episodes | 10 minimum (`50000 .. 50009`), 30 ideal (`50000 .. 50029`) |

Two policies at 1,000 episodes, plus baselines that are not trained, is the training compute. A forward pass of this size is well under a millisecond on CPU, and 1,000 episodes are \(2 \times 10^{5}\) events. A conservative allowance is on the order of 30–90 minutes per policy if the step loop is in Python rather than vectorized. Evaluating 30 held-out episodes across the baselines is cheap next to training and is the ideal. Evaluating 10 is the floor for a final table. A smoke train of a few dev episodes is part of the tests so a broken loss is obvious in seconds. Three test episodes are a debug view, not a result.

No GPU. No sentence-transformer in the training loop. No Ollama call in the training loop. MiniLM remains optional for a demo encoder and is not on the pre-registered path.

---

## 18. Implementation phases

Nothing here starts until this revision is approved. New code lives in `memrl_v2/` and `experiments/v2/`. New tests are new modules. `tests/test_memrl.py` and the v1 package stay as they are.

**Phase 1. Environment, support models, baselines.** Structured stream, the training mixture, value checker using §7.3, slot array, FIFO, LRU, LFU, random, greedy utility, ranker trained only on `6000 .. 8999` and threshold-tuned only on `9000 .. 9199`, utility labels from `2000 .. 4999` with early stopping on `5000 .. 5199`, leakage tests, the four temporal label tests, metric logger, toy DP. Exit: on dev seeds, LFU beats random; on rare-critical queries in the utility-validation range, LFU trails the offline heuristic; the whitelist and supersession label tests pass; \(\hat{u}\) is not identical to noisy importance on the utility-validation shift and rare-critical slices; the saved ranker file records its train and validation ranges.

**Phase 2. PPO agent. This is the required centrepiece.** Shared slot encoder, per-slot logits, ignore logit, critic, GAE as in §10.2, actor loss on fact steps only, seeded training on `1000 .. 1999`, checkpoint and config dump, learning curve plus the critic diagnostics in §10.2. Train the with-utility policy and the without-utility policy for the episode budget in §17. Smoke checks use episode seeds `0, 1, 2` only. Exit: actor loss runs on fact steps only, slot occupancy changes, the two checkpoints differ by the utility coordinates, and neither training log reads a seed in `50000 .. 50029`.

**Phase 3. Comparison.** The four suites, matched \((C, K)\), same frozen ranker hash on every primary row. Minimum table: 10 held-out episodes. Ideal table: 30. Methods: PPO with utility features, PPO without, random, FIFO, LRU, LFU, greedy utility. Exit: the file states the tier, reports paired intervals only at \(n \ge 10\), uses significance language only at \(n = 30\), and includes cells PPO does not win. A ranker ablation, if run, is a second file.

**Phase 4. Demo adapter, only after Phase 3.** A selectable policy on `MemoryManager` that calls the trained actor. v1's Q-learning path stays available. LLM inference stays out of Phases 1–3.

---

## 19. Risks and limitations

These are expected, and the report should be ready to show them.

1. **PPO may tie or lose to LFU on stationary data.** Usage and recency are in the state, so the policy can rediscover LFU, and the action-agreement log will show it. A tie on suite 1 is a satisfactory course outcome.

2. **PPO may lose to the greedy utility baseline.** The regressor is trained on a direct hindsight target. The policy is trained on a noisy delayed return. If \(\hat{u}\) is well calibrated, argmin \(\hat{u}\) is a strong rule and 1,000 episodes may not beat it. The ablation still answers whether those features improve PPO relative to PPO without them. That comparison is required even when both lose to the greedy rule.

3. **Variance and small \(n\).** On-policy updates and 0/1 rewards move from episode to episode. A 3-episode dev slice can reorder methods by chance. The final write-up uses at least the 10-episode tier and does not say "significant" unless the 30-episode tier was actually run. A one-episode gap is not a win.

4. **Credit assignment remains open after the \(\gamma\) change.** \(\gamma^{30} \approx 0.74\) is the return weight. \((\gamma\lambda)^{30} \approx 0.16\) is the trace weight on \(\delta_{t+30}\), and that residual depends on the critic. A long gap between a write and a hit can still produce a near-zero advantage. The §10.2 diagnostics are how that failure is seen: flat success, a critic stuck near 0, or advantages that grow only at short delays. The response is to check the trajectory and the value fit before adding a larger network.

5. **Entropy collapse.** The policy can lock onto ignore, or onto slot 0. The entropy coefficient is there to slow that. Log the entropy and the action histogram each update.

6. **Utility leakage and ranker leakage.** A feature that contains a future query id will make PPO look solved. The whitelist test and the §7.3 label tests are blocking. A ranker trained or tuned on `50000 .. 50029` would make every method look better and would hide retention differences. The primary table records one ranker hash and the seed ranges used to produce it.

7. **A perfect `kind=critical` bit makes suite 3 trivial.** The generator hides or flips that bit at a reported rate. One reported rate is high enough that the bit is absent and the fair result is a tie with LFU.

8. **Shift memorization.** The hot attribute id is randomized. A policy that always clears slot 0 at step 50 has not adapted.

9. **Structured records are not a dialogue benchmark.** This project does not claim transfer to an open LLM agent. The demo is a demo.

10. **The offline heuristic is not an optimum** of admission, replacement, and retrieval together. The toy DP is the only place the word optimal is available, and only for that toy.

11. **Compute slack.** A naive Python step loop can miss the 90-minute estimate. If a profile shows that, vectorize the encoder before adding width, episodes, or a second algorithm.

---

## 20. Expected course outcomes

These are the outcomes the build is judged on. They are not novelty claims.

1. **A PPO agent that manages the bank.** On each fact it chooses ignore or a slot write. The observation is the slot array, the candidate, and the interest mix. The action dimension is \(C+1\). Query answering is a separate ranker under \(K\).

2. **A matched comparison.** At the pre-registered \((C, K)\), success of PPO with utility features against random, FIFO, LRU, LFU, and the greedy utility controller, on stationary, rare-critical, supersession, and randomized-shift suites. The table uses the 10-episode minimum or the 30-episode ideal from §14, with the tier named, one shared ranker hash, and committed per-seed rows. Paired intervals start at 10 episodes. Significance language starts at 30.

3. **The utility ablation.** The same budget and ranker, with and without \(\hat{u}\) and \(\hat{d}\). This is the evidence that the estimator helps the reinforcement learner, if it does.

4. **An honest v1 postmortem, already in §3.** Q-learning lost to the caches because it could not name a slot and because it stored too little. The published Q row is an unseeded sample. The foresight controller is a heuristic. That record stays in the course write-up so the new table is not compared with the old normalized-to-oracle scores.

The directional hope, stated as a hypothesis, is that PPO with utility features beats LFU on rare-critical, supersession, and the shift, and does not fall materially behind LFU on the stationary suite. A completed table that rejects part of that hope is still a completed project. A policy that cannot be run from a seed, or a table that swaps in the greedy rule and calls it PPO, is not.

### Background reading

When the course report cites neighbors, this is the relevant set. It is not a systematic review.

- Bélády, IBM Systems Journal, 1966. Offline MIN for paging.
- Vietri et al., LeCaR, HotStorage 2018.
- Song, Berger, Li, and Lloyd, Learning Relaxed Belady, NSDI 2020. The precedent for predicting reuse from online features. In this project that predictor is a feature and a baseline, not the submitted policy.
- Schulman et al., Proximal Policy Optimization Algorithms, 2017. The update used in §10.
- Zaheer et al., Deep Sets, NeurIPS 2017. The slot pool in §8.
- Packer et al., MemGPT, arXiv:2310.08560. LLM-managed tiers. Not the training loop here.
- Park et al., Generative Agents, UIST 2023.
- Survey of LLM-agent memory, arXiv:2404.13501.
- Memory-R1, arXiv:2508.19828. PPO over memory operations inside an LLM. The split between a memory manager and an answerer is the part this design keeps. Fine-tuning the LLM is the part it does not: training runs on CPU without a language model in the step.

---

## Decision gate

This version is the one to approve or send back. Implementation stays stopped until that approval is explicit.

**Approved architecture, unchanged by these corrections.** PPO is the memory manager. It acts only on a fact. The action is ignore or write into one of \(C\) slots. The state is the fixed slot array, the candidate, utility features on the with-utility run, and the recent and lifetime query-mix summaries. A frozen utility estimator supplies those features and defines the greedy baseline. A separate frozen ranker is shared by PPO with utility features, PPO without them, LFU, LRU, FIFO, random, and greedy utility. Both PPO runs are required. Training is on CPU, with no LLM call in the loop. MemRL 1.0 is not edited.

**Corrections now in the document.**

1. Development uses episode seeds `0 .. 99`, including a 3-episode smoke slice. The minimum final comparison is 10 held-out episodes (`50000 .. 50009`). The ideal report is 30 (`50000 .. 50029`). Utility training, utility validation, ranker training, ranker validation, PPO training, and test occupy disjoint ranges (§14). Three seeds support no significance claim.
2. \(\gamma^{30} \approx 0.74\) is the return weight. \((\gamma\lambda)^{30} \approx 0.16\) is the GAE trace weight on the TD residual 30 steps later, which still depends on the critic (§10.2). Learning curves and critic diagnostics are required before a credit-assignment claim.
3. Utility labels follow §7.3. A superseded fact gets no credit for later current-value queries, can get credit for historical queries inside its validity interval, and gets change-detection credit only as an endpoint of the change that query names. Ground truth is used while labels are built and is absent from online features. The four label tests are blocking.
4. The ranker is trained on `6000 .. 8999`, tuned on `9000 .. 9199`, and frozen. Retraining or a lexical ablation is a separate table, so primary success differences are retention differences.

**Training formulation.** \(C = 8\), \(T = 200\), \(K = 2\), 1,000 episodes on seeds `1000 .. 1999`, clip \(0.2\), entropy coefficient \(0.01\), GAE with \(\gamma = 0.99\) and \(\lambda = 0.95\). The actor updates on fact steps only.

**Still unresolved.** PPO may match LFU on stationary data and may lose to the greedy utility rule. The trace weight \(0.16\) can hide long-delay hits if the critic is weak. A visible `kind=critical` bit can make the rare-fact suite trivial unless it is noised. The offline heuristic is not an optimum. Structured episodes are not a dialogue benchmark. Wall-clock time may exceed the 30–90 minute estimate if the step loop stays in pure Python.

**Blocked until a later explicit approval.** Creating `memrl_v2/`, editing v1 source, training, and running experiments.

**Done, once implementation is approved and finished, means** seeded checkpoints, the §10.2 diagnostics, and a per-seed table at the 10-episode minimum or the 30-episode ideal, with one ranker hash across the primary methods.
