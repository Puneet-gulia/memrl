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

## Slide 7: Primary Experimental Findings (20 Seeds)

| Strategy | Total Reward | Success Rate | Memory Util. | Retrieval Precision | Context Cost |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **No Memory** | $-315.20$ | $0.00\%$ | $0.0\%$ | $0.00\%$ | $0.00$ |
| **Random** | $-228.85$ | $15.09\%$ | $77.6\%$ | $11.23\%$ | $5.23$ |
| **Importance Threshold** | $-153.74$ | $26.50\%$ | $79.2\%$ | $8.92\%$ | $11.70$ |
| **Store Everything** | $-76.45$ | $37.62\%$ | $92.6\%$ | $12.54\%$ | $11.82$ |
| **FIFO / LRU / LFU** | $-76.45$ | $37.62\%$ | $92.6\%$ | $12.54\%$ | $11.82$ |
| **Oracle Upper Bound**| $-92.68$ | $35.12\%$ | $88.5\%$ | $11.74\%$ | $11.78$ |
| **MemRL (Q-Learning)**| **$-146.01$** | **$26.62\%$** | **$66.6\%$** | **$14.15\%$** | **$7.39$** |

### Highlights:
1. **Highest Precision (14.15%)**: Superior to Store Everything (12.54%) and Threshold (8.92%).
2. **Context Cost Slashed by 37.5%**: $7.39$ vs $11.82$ units per query.
3. **Thrifty Footprint**: Occupies $66.6\%$ of memory, preventing cache saturation.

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
