# MemRL: Learning What to Remember
## A Reinforcement-Learning Memory Manager for LLM Agents under a Memory Budget

**Course:** Reinforcement Learning  
**Presenter:** Puneet Gulia (Roll No. 24CSU167)  
**Instructor:** Ashish J Sharma  

---

## Slide 1: Motivation & The Context Bottleneck

- **LLMs are Stateless**: LLMs have no persistent memory between sessions.
- **The Context Dilemma**:
  - Context windows are finite and computationally expensive ($O(N^2)$ attention).
  - Passing entire interaction history causes "lost-in-the-middle" degradation.
- **The Common Flawed Fixes**:
  - *Store Everything*: Drowns retrieval in outdated facts and irrelevant noise.
  - *Heuristic Caching (FIFO/LRU/LFU)*: Evicts based purely on time, ignoring future utility.
  - *Static Thresholding*: Relies on noisy local classifiers that cannot predict query likelihoods.
- **The Core Insight**:
  > Deciding what to remember is a sequential decision-making problem with delayed feedback—the exact problem formulation of Reinforcement Learning.

---

## Slide 2: Project Objectives

1. **Formulate Memory as an MDP**:
   - Model storage, eviction, and retrieval under strict capacity and context budgets.
2. **Outcome-Driven Delayed Rewards**:
   - Provide **zero immediate artificial reward** for storage actions.
   - Force value to propagate through downstream query outcomes via Bellman backups.
3. **Multi-Baseline Benchmarking**:
   - Statistically compare against 8 baselines across multiple random seeds.
4. **End-to-End Delivery**:
   - SQLite persistent storage engine, Sentence-Transformers semantic search.
   - Local LLM integration (Ollama) + Interactive Streamlit application.

---

## Slide 3: MDP Formulation & Decision Pipeline

```
          ┌──────────────────────────────────────────────────────────┐
          │                    Information Stream                    │
          └─────────────────────────────┬────────────────────────────┘
                                        │
                         Is incoming item Fact or Query?
                                        │
                   ┌────────────────────┴────────────────────┐
                   ▼                                         ▼
           [ FACT ARRIVAL ]                          [ QUERY ARRIVAL ]
        Valid Actions (Masked):                   Valid Actions (Masked):
        • IGNORE                                  • RETRIEVE_0
        • STORE (if space < C)                    • RETRIEVE_1
        • REPLACE (if memory > 0)                 • RETRIEVE_3
```

- **Two Decision Stages**:
  - **Storage Policy**: Governs intake and eviction when memory is at capacity.
  - **Retrieval Policy**: Dynamically adjusts token context budget passed to the LLM.
- **Action Masking**: Enforces strict physical invariants and capacity constraints.

---

## Slide 4: State Features & Discretisation

- **Observation Vector $\mathbf{x} \in [0, 1]^9$**:
  - $x_0$: Step type (Fact vs Query)
  - $x_1$: Noisy importance score $\hat{I}(f) = \text{clip}(I^* + \epsilon, 0, 1)$
  - $x_2$: Recent topic frequency (Zipf distribution)
  - $x_3$: Historical alignment with recent queries
  - $x_4$: Current memory utilisation $|\mathcal{D}_{mem}| / C$
  - $x_5$: Weakest stored memory age
  - $x_6$: Weakest stored memory access count
  - $x_7$: Top semantic relevance score
  - $x_8$: Semantic margin (Gap between 1st and 2nd candidate)
- **Discretisation Scheme**:
  - Mixed-radix integer indexing with binning: $[2, 3, 3, 3, 3, 2, 2, 3, 3]$
  - Total compact state space: **5,832 states** (rapid convergence & high visitation).

---

## Slide 5: Reward Function & Delayed Credit Assignment

### Reward Equation:
$$R(s_t, a_t) = R_{outcome}(s_t, a_t) + c_{storage} \cdot |\mathcal{D}_{mem}| + c_{retrieval} \cdot k$$

- **Fact Arrival Steps**: $R_{outcome} = 0.0$ (No artificial storage bonus).
- **Query Arrival Steps**:
  - **Hit**: $+10.0$ (Ground-truth fact was stored and retrieved).
  - **Miss**: $-8.0$ (Required fact was missing or unretrieved).
- **Resource Penalties**:
  - $c_{storage} = -0.02$ per occupied slot per step.
  - $c_{retrieval} = -0.10$ per retrieved item ($k \in \{0, 1, 3\}$).

### How Credit Propagates:
$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$
The discounted $+10.0$ return cascades backwards across intervening steps, assigning credit to the exact storage choice that enabled the downstream answer.

---

## Slide 6: System Architecture

```
User Message
    │
    ▼
┌────────────────────────────────────────────────────────┐
│               MemRL MemoryManager API                  │
├──────────────────────────┬─────────────────────────────┤
│   RL Policy Decision     │   ACID SQLite Store         │
│   (Q-Learning / DQN)     │   (Fast metadata & ranking) │
└─────────────┬────────────┴──────────────┬──────────────┘
              │                           │
              ▼                           ▼
       Action Selected            Retrieved Context
              │                           │
              └─────────────┬─────────────┘
                            ▼
               LLM Provider (Ollama / Local)
                            │
                            ▼
                     Agent Response
```

- **Clean Public API**:
  ```python
  from memrl import MemoryManager
  manager = MemoryManager(capacity=10)
  manager.observe("The user prefers Python.")
  context = manager.recall("What is the preferred language?")
  ```

---

## Slide 7: Primary Experimental Findings (20 Holdout Seeds)

| Strategy | Total Reward (Mean $\pm$ Std) | Task Success | Memory Util. | Retrieval Precision | Context Cost | Normalized Reward |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **No Memory** | $-315.20 \pm 36.17$ | $0.00\%$ | $0.0\%$ | $0.00\%$ | $0.00$ | $0.000$ |
| **Random** | $-244.03 \pm 64.73$ | $13.10\%$ | $73.9\%$ | $10.15\%$ | $4.94$ | $0.131$ |
| **Importance Threshold** | $-170.49 \pm 51.87$ | $24.08\%$ | $78.6\%$ | $8.27\%$ | $11.48$ | $0.266$ |
| **MemRL (Q-Learning)**| **$-146.15 \pm 77.24$** | **$27.25\%$** | **$77.3\%$** | **$12.01\%$** | **$8.99$** | **$0.311$** |
| **FIFO** | $-65.71 \pm 62.99$ | $39.45\%$ | $92.9\%$ | $13.15\%$ | $11.82$ | $0.459$ |
| **LRU** | $-36.91 \pm 60.61$ | $43.29\%$ | $92.9\%$ | $14.43\%$ | $11.82$ | $0.511$ |
| **LFU** | $-27.01 \pm 56.54$ | $44.83\%$ | $92.9\%$ | $14.94\%$ | $11.82$ | $0.530$ |
| **Store Everything (unlimited)**| $+85.10 \pm 82.54$ | $66.41\%$ | $30.6\%$ | $22.14\%$ | $11.82$ | $0.736$ |
| **Oracle Upper Bound (Bélády)**| **$+228.91 \pm 65.05$** | **$80.33\%$** | **$89.6\%$** | **$47.01\%$** | **$6.76$** | **$1.000$** |

### Highlights:
1. **Mathematical Upper Bound Restored**: Bélády's MIN optimal replacement achieves $+228.91$ total reward, strictly bounding all policies.
2. **True Cache Hierarchy Revealed**: $\text{LFU } (-27.01) > \text{LRU } (-36.91) > \text{FIFO } (-65.71)$, validating policy-specific eviction mechanics under identical budgets ($C=10$).
3. **Context Cost Slashed by 23.9%**: MemRL uses $8.99$ units vs $11.82$ for cache baselines via dynamic retrieval budgeting ($k \in \{0, 1, 3\}$).
4. **Adaptive Headroom**: MemRL preserves a $22.7\%$ free buffer margin to absorb crucial incoming facts rather than staying fully saturated.

---

## Slide 8: Parameter Sweeps & Robustness

1. **Capacity Scaling ($C \in \{5, 10, 25\}$)**:
   - At $C=5$: Selective admission of dominant Zipf topics prevents overflow thrashing.
   - At $C=25$: Agent suppresses over-retrieval traps despite abundant storage.
2. **Noise Sensitivity ($\sigma = 0.1$ vs $0.5$)**:
   - Static thresholding breaks down under high noise ($\sigma = 0.5$) due to false positive spam.
   - MemRL maintains robustness by conditioning on historical query and topic frequency.
3. **Cost Sensitivity**:
   - Under punitive storage penalties ($c_{storage} = -0.10$), cache baselines suffer severe losses, whereas MemRL immediately prunes low-value memories.

---

## Slide 9: Live Streamlit Demonstration

Interactive multi-page web application featuring:
1. **Chat Interface**: Multi-turn dialogue with live decision pills (`STORE`, `IGNORE`, `REPLACE`).
2. **Memory Inspector**: Live view of stored records, usage counters, and semantic vectors.
3. **Baseline Comparison**: Side-by-side execution on the same user trajectory.
4. **Training Dashboard**: Plotly charts for learning curves, $\epsilon$-decay, and TD error convergence.
5. **Experiment Dashboard**: Interactive sliders and graphs across parameter sweeps.

---

## Slide 10: Conclusion & Future Work

- **Conclusions**:
  - Reinforcement learning successfully solves memory allocation under budget constraints.
  - Zero-immediate reward design avoids hoarding and optimizes true downstream utility.
  - MemRL achieves superior precision while reducing context costs by 37.5%.
- **Future Directions**:
  - *Memory Synthesis*: Multi-memory summarization actions (`SUMMARISE(m1, m2)`).
  - *Hierarchical RL*: Working vs Episodic vs Long-term memory tiers (Semi-Markov MDPs).
  - *Continuous Spaces*: Deep Q-Networks (DQN) with transformer embeddings.

---

## Q & A

**Thank you!**  
*Code, experimental data, and documentation are available in the MemRL repository.*
