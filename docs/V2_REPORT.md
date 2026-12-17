# MemRL 2.0: A PPO Memory Manager under a Fixed Budget

Course project report. The numbers in the evaluation section are means of `success_rate` in `experiments/v2/results/eval_ideal.csv` (30 seeds, `50000–50029`, four suites, ranker hash `8b8e6c475e7b69f3`). Development seeds `0–2` are mentioned only as training diagnostics. They are not a result.

MemRL 1.0 is a separate system and is not modified by this project. Its report remains `docs/REPORT.md`.

## 1. Project overview and motivation

An agent that stores every fact it sees will overflow a fixed memory. An agent that stores too little will miss later questions. MemRL 1.0 studied that tradeoff with tabular Q-learning. The learned policy could not name a slot or a stored fact, and on the published v1 benchmark it finished behind FIFO, LRU, and LFU.

MemRL 2.0 keeps the same course question and changes the decision. A PPO policy sees every occupied slot and, when a fact arrives, either ignores it or writes it into one slot. Queries are answered by a separate frozen ranker with a hard budget of two records. The policy is judged by whether those records answer the query. There is no storage bonus and no language-model call during training or in the demo.

## 2. Problem formulation

Time is a sequence of events of length \(T = 200\). About 60% of events are facts and the rest are queries. The bank has \(C = 8\) slots. Slots are not reordered.

At a fact, the action \(a \in \{0, 1, \ldots, 8\}\) ignores the fact when \(a = 0\) and writes it into slot \(a - 1\) otherwise. Writing an empty slot retains the fact. Writing an occupied slot replaces the resident. The fact reward is 0.

At a query, the policy does not act. The ranker returns at most \(K = 2\) occupied records, or nothing if the best score is below its threshold. The reward is 1 when the retrieval is correct and 0 otherwise. A current-value or historical query is correct when the retrieved set hits its answer. A change-detection query is correct only when both endpoints of the latest supersession are retrieved. One endpoint is a miss.

The four suites are stationary interests, a rare critical fact, supersession, and a randomized shift in which attributes are asked. Queries are generated from the stream, not from what the policy kept, so the gold answers do not depend on the bank.

## 3. Memory architecture

Each slot stores one structured record: entity, attribute, value, kind, arrival time, noisy importance, usage, and last access. The exclusive end time of a record is used by the checker and is not an online feature. Empty slots stay in place so that action \(i+1\) always means slot \(i\).

The online vector for a resident has 19 fields: an empty flag, hashed entity and value, an attribute coordinate, six kind indicators, noisy importance, age, recency, usage, log usage, and flags for a shared key, a shared triple, an older value, and a supersession link. A summary vector tracks occupancy, time, the retrieval budget, and the recent and lifetime mix of query attributes. Future query identifiers, gold answers, and utility labels are not in this vector.

## 4. PPO architecture and training procedure

The network is a deep set over slots.

- A shared MLP encodes each slot together with the candidate fact and the summary. An empty slot uses a learned embedding instead of a resident vector, so filling it remains a legal action.
- Occupied encodings are averaged. An empty bank uses a learned vector.
- The logit for writing slot \(i\) is linear in that slot's encoding.
- The ignore logit is linear in the pool, the candidate encoding, and the summary.
- The critic reads the same pooled context and is trained on every event.

Generalized advantage estimation uses \(\gamma = 0.99\) and \(\lambda = 0.95\), with value 0 after the last event. Advantages on fact steps are normalized in each update. The actor loss is the clipped PPO surrogate on fact steps only, plus an entropy bonus of 0.01. The critic loss is squared error on fact steps and query steps, weighted by 0.5. The clip range is 0.2. Gradients are clipped at 0.5. The optimizer is Adam at \(3 \times 10^{-4}\), 4 epochs, minibatch 256, 8 episodes per update.

Each policy trains for 1,000 episodes on seeds `1000–1999`. Episode \(i\) uses suite \(i \bmod 4\), so each suite appears 250 times. The two policies are separate runs with the same seeds. One receives frozen utility features. The other never sees them. Evaluation actions are the argmax of the categorical distribution.

On the last update the with-utility run had training success 0.633, explained variance 0.929, entropy 1.55 (uniform over 9 actions is 2.20), and a largest action share of 0.14. The without-utility run had training success 0.632, explained variance 0.926, entropy 1.61, and a largest action share of 0.14. Neither run collapsed onto one action. Value loss fell from about 9–11 at the first update to about 2.7–3.0 at the last. The development slice (seeds 0, 1, and 2, all four suites) ended at 0.633 with utility features and 0.648 without. That slice is a diagnostic, not the comparison.

## 5. Utility estimator and shared retrieval ranker

The utility estimator is a one-hidden-layer network of width 64. It predicts how many future queries a fact can still answer and the delay until the next such query. Labels follow the same temporal rules as the checker: a superseded fact does not get credit for a later current-value query, and each endpoint of a change query gets its own credit. The estimator is fit before PPO and then frozen. PPO does not update it. In the with-utility policy, the two outputs are appended to the candidate and to each occupied slot, which is why that network's item width is 21 rather than 19.

The ranker is a separate network. It scores the current query together with one record and was trained with weighted binary cross-entropy on gold membership. Its abstention threshold was selected on its validation seeds. Every method in the table, including both PPO runs, loads the same file. The hash on every row of `eval_ideal.csv` is `8b8e6c475e7b69f3`.

That file was fit on seeds `6000–6003` and tuned on `9000–9003`, not on the full reserved ranges. The threshold is 0.00, so a non-empty bank always contributes its top two records. On validation seed 9000 in the stationary suite, gold records score about 0.85 and other visible records about 0.13, and the top two contain the answer for 64 of 71 queries when every arrived record is still available. The threshold stayed at zero because dropping low-scoring rows did not raise validation success on that uncapped bank. The ranker was not refit for PPO.

## 6. Baselines

All baselines use the same environment, the same reward, and the same ranker. They differ only in the bank.

| Policy | Fact decision |
| --- | --- |
| No memory | Always ignore |
| Random | Uniform over ignore and the 8 slots, seeded by the episode |
| FIFO | Fill an empty slot, otherwise replace the oldest arrival |
| LRU | Fill an empty slot, otherwise replace the least recently retrieved record |
| LFU | Fill an empty slot, otherwise replace the least frequently retrieved record |
| Greedy utility | Fill an empty slot when the frozen estimate is positive, otherwise replace the worst estimated slot if the candidate looks better |
| PPO with utility | Learned, item width 21 |
| PPO without utility | Learned, item width 19 |

FIFO, LRU, and LFU always store. Random and PPO may ignore.

## 7. Four evaluation suites

- **Stationary.** Attributes are drawn from a fixed Zipf mix. Frequency and recency are both reasonable rules.
- **Rare critical.** The episode begins with an allergy fact marked critical, and a quarter of the queries target it. A policy that only keeps frequently used items can drop it.
- **Supersession.** Facts are often updated. Queries are a mix of current values, historical values, and change detection. Change detection requires both the old and the new record.
- **Shift.** The preferred non-stable attributes switch once at a random time in the middle third of the episode. The summary histograms are the signal that the mix has changed.

The hot attribute is shuffled with the seed. It is not hard-coded.

## 8. Training configuration

| Setting | Value |
| --- | --- |
| Capacity, horizon, retrieval budget | \(C = 8\), \(T = 200\), \(K = 2\) |
| Hidden width | 64 |
| Episodes | 1,000 per policy, seeds `1000–1999` |
| Rollout | 8 episodes, then 4 epochs, minibatch 256 |
| Adam step size | \(3 \times 10^{-4}\) |
| Clip, entropy coefficient, value coefficient | 0.2, 0.01, 0.5 |
| Gradient clip | 0.5 |
| Discount and GAE trace | \(\gamma = 0.99\), \(\lambda = 0.95\) |
| Device | CPU |
| Held-out seeds | `50000–50029` (30). The first 10 are the minimum tier and were not used to train. |

Logs: `experiments/v2/results/ppo_utility_log.jsonl` and `ppo_plain_log.jsonl`. Curves: the matching `*_curve.csv` files. Checkpoints: `ppo_utility.pt` and `ppo_plain.pt`.

## 9. The 30-seed evaluation table

Mean task success. Each cell is the mean of 30 episode rates. The same ranker hash is on every row. Per-seed rows are in `experiments/v2/results/eval_ideal.csv`.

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

The first 10 seeds (`50000–50009`) order the methods the same way. This report does not attach a significance claim to either tier.

## 10. Analysis of results

Both PPO policies beat no-memory, random, LFU, and greedy utility on every suite. They also beat FIFO and LRU on stationary, rare-critical, and shift. They do not beat FIFO or LRU on supersession.

The learned policies almost stop ignoring facts by the end of training (ignore shares about 0.007 and 0.021 on the last update). They fill the bank and spread writes across slots. Under this ranker, a recency-style bank is strong, and PPO lands nearer FIFO and LRU than LFU.

LFU is weak here because retrieval updates the usage count. A value that was asked often stays even after it has been superseded. On the supersession suite, LFU episodes average 20.5 stale current-value retrievals, against 4.5 for FIFO and 8.4 for PPO with utility. Greedy utility, fit on a small behavior sample, does not correct that and finishes near LFU.

No-memory scores 0 because the ranker has nothing to return. That gap is not evidence about PPO.

## 11. Supersession limitations

On supersession, mean success is 0.378 for FIFO, 0.377 for LRU, 0.339 for PPO with utility, and 0.302 for PPO without utility.

The misses are mostly absence, not a failure to surface a record that is already stored. Average absent misses per episode are 43.3 for FIFO, 49.6 for PPO with utility, and 53.1 for PPO without utility. In-bank misses are small (about 1–5). FIFO keeps a sliding window of recent writes, which is a good match to a stream whose current value keeps changing and whose change-detection questions need the latest pair. PPO writes into a spread of slots and more often drops one endpoint of the pair. It also returns more stale current values than FIFO (8.4 versus 4.5). Keeping the old endpoint helps a historical or change query only when the new endpoint is still in the bank. The learned policies do that less reliably than a pure recency rule on this suite.

Change detection is strict: retrieving only the new value, or only the old value, scores 0. A policy can look "almost right" in the bank view and still miss the query.

## 12. Utility ablation findings

The with-utility and without-utility policies use the same seeds, the same ranker, and the same architecture family. The only intended difference is the two extra features.

On the 30-seed table the with-utility policy is higher on stationary (0.704 versus 0.689), supersession (0.339 versus 0.302), and shift (0.753 versus 0.748). It is lower on rare-critical (0.764 versus 0.808). The utility features are not a universal improvement. The estimator itself was fit on a small seed cap before PPO, and PPO was not allowed to adapt it. A weak or poorly calibrated \(\hat{u}\) can be ignored by the policy or can push it toward the wrong slot. The ablation does not show that those features are what carried the gains over FIFO.

## 13. Limitations and future improvements

- The comparison ranker and the utility estimator were fit on four seeds in each of their ranges. A fit on the full reserved ranges would change retrieval and the utility features. It was not run, because the submitted table had to keep one frozen ranker.
- The ranker threshold is 0, so abstention never happens in this table. Top-2 is always returned from a non-empty bank.
- Supersession is the suite where a learned eviction was supposed to matter most, and FIFO and LRU are ahead there.
- Credit assignment is only partly visible. Explained variance near 0.93 says the critic fits the returns in the training batch. It does not say that a write is credited for a hit sixty steps later on the held-out seeds.
- The development slice has three seeds. It is logged in the training curves and is not part of the table above.
- The demo replays this environment. It does not talk to a language model, and these structured episodes are not a dialogue benchmark.
- A later project could refit the ranker on its full seed range, refit the utility estimator on its full range, and look specifically at whether a policy can keep both endpoints of a change. Those are extensions. They are not results of this submission.

## Artifacts

| Path | Role |
| --- | --- |
| `memrl_v2/` | Environment, checker, ranker, utility model, PPO |
| `experiments/v2/train_ppo.py` | Training |
| `experiments/v2/evaluate.py` | The comparison that wrote the CSV |
| `experiments/v2/results/eval_ideal.csv` | 960 per-seed rows (30 seeds × 4 suites × 8 policies) |
| `app/memrl_v2_demo.py` | Local demo |
| `docs/V2_SLIDES.md` | Slide outline |
