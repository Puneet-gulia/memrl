# MemRL recording

When a durable project fact appears, record it with MemRL `memory_record`. Ordinary file edits are already captured. Do not record those again.

- What the project does: type `claim`, one sentence.
- A decision: type `decision`. Include the reason in that sentence with "because", "so that", or "in order to".
- A feature: type `observation` or `decision`. Name it as `the ledger feature` or `feature: receipt-export`. The name is one token of letters, digits, and hyphens.
- Unfinished work: type `task`, one sentence.
- A bug: type `observation`, and include "bug", "error", or "failed". When it is fixed, record another memory that says "fixed" or "resolved" and repeats the same wording.
