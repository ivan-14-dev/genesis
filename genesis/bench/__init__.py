"""Public benchmarks: GENESIS measured on test sets it did not generate itself.

Every suite reads a dataset that the user downloads once (``python -m genesis eval fetch``) from its official
source. Nothing here is used for training or tuning: the suites only *measure*. Each report records the dataset
revision, the exact items sampled, the GENESIS commit and naive baselines, so a score can be reproduced and
compared across versions (see ``docs/EVALUATION.md``).
"""
