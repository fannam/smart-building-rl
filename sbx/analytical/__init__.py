"""Approach A: analytical control.

The public Heat-Balance Dispatch controller with tuned constants, a weather regime and a per-zone occupancy tracker
(`controller/`), oracle and ceiling studies that read the simulator's hidden state (`oracle/`, `oracle_occupancy.py`,
`occupancy_log.py`) and CMA-ES tuning of controller constants (`tune.py`). Submissions are built by
`submission/analytical/build.py`. Shared harness (env, evaluate, scenarios, score) lives in `sbx/`.
"""
