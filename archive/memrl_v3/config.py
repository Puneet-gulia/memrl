"""Development-grid settings for MemRL 3.0.

Test seeds ``50000–50029`` are not read by this package's evaluation entry point.
"""

from __future__ import annotations

from memrl_v2.config import SUITES

DEV_SEEDS = range(0, 100)
CAPACITIES = (4, 8, 16, 32, 64)
RETRIEVAL_LIMITS = (1, 2, 4)
POLICIES = ("fifo", "lru", "lfu", "unlimited")

# Operating-point rule, fixed before the development grid is read.
# K = 2 because a change query needs two versions. K = 1 cannot return that pair.
# C is the smallest grid capacity whose macro FIFO success at K = 2
# remains at least ``MEANINGFUL_GAP`` below the unlimited-capacity diagnostic.
OPERATING_K = 2
MEANINGFUL_GAP = 0.05
