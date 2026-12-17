# Admission trace

Agent `seed_1`, suite `stationary`, generator seed `0`, C=4, K=2, greedy.

The bank below is the memory **before** the action. The candidate is not yet a resident.

## Bank

- version 4: budget=high, t_from=3, closed, usage=0, confirmations=1, admitted_at=3
- version 5: budget=low, t_from=4, open, usage=1, confirmations=2, admitted_at=4
- version 7: noise:8=n8, t_from=8, open, usage=0, confirmations=1, admitted_at=8
- version 8: noise:9=n9, t_from=9, open, usage=0, confirmations=1, admitted_at=9

## Candidate

- version 6: language=python
- original t_from=7, open=True, confirmations=2
- readmission of an evicted version: True

## Q-values

- `reject`: 26.2708
- `replace:4`: 26.4061
- `replace:5`: 26.3759
- `replace:7`: 26.4489 ← selected
- `replace:8`: 26.4018

Selected `replace:7` at t=10. Evicted version: 7.

Reject is always legal. A free seat is a different action from replacing a resident. The same network scored every row; the victim features are the only part that changes.

This episode contained 13 readmission decision(s).

## Queries before the next decision

- t=11 current allergy: absent
- t=12 current budget: hit
- t=13 current budget: hit
