# Approach B: reinforcement learning

Status (2026-12-14): built and tested; one local 2-hour run (304k steps) scored −0.26% vs p12 on val (56 × 7 d),
gate (≥ +1%) not met. Details: PLAN.md, "Approach B".

## Ours: a residual on HBD's targets

| File | What |
|---|---|
| `residual.py` | `ResidualHBD`: p12 (`TrackedRegimeHBD` + `tracked_mht5_m10.json`) plus a residual on its own targets: per-zone shift of the lower and upper limit (±1 K, engaged hours only), building-wide hot-water target (±8 K), dispatch comfort weight (×½..×2), warm-up lead (×½..×2). Zero action = p12 bit-exactly. `features()` = 12 per-zone + 20 building inputs. |
| `nets.py` | One shared network for any building size: per-zone encoder, mean-pooled context, zone head, building head, critic. Head outputs start at 0. |
| `train.py` | PPO, persistent rollout workers (one simulator each), episodes cut at 7 days with critic bootstrap, deep-cold weighted draws from the `tune` split, running return scaling, KL early stop. Writes `results/rl/<run>/ckpt_<steps>.pt` and `eval_<steps>.json`. |
| `policy.py` | `RLPolicy` (mean action) for `sbx.evaluate`: `sbx.rl.policy:RLPolicy@results/rl/<run>/eval_<steps>.json`. |

Why targets and not actuators: HBD solves for the cheapest operating point inside [low, high], so a shifted band is
followed rather than cancelled (the reference's PI loop cancelled its residual), and the warm-up lead and the
hot-water tank (the levers the reference could not reach) are actions here.

Splits: train on `tune` (168 generated scenarios), pick checkpoints on `val` (56), keep the 30 kit scenarios
untouched as the public predictor. Gate: a checkpoint must beat p12 by ≥ 1% on val, else stop (prior: the clairvoyant
oracles over HBD found ~0–2%, PLAN.md M5/m11/m13).

```bash
SBX_SLOW=1 .venv/bin/python -m pytest -q tests/test_rl_residual.py      # zero residual == p12
.venv/bin/python -m sbx.rl.train --run smoke --workers 2 --n-steps 256 --total-steps 2048 --episode-steps 576
WORKERS=30 HOURS=10 bash results/rl_long.sh                              # Vertex: long run + val eval
```

Measured locally (smoke): ≈ 35–45 steps/s per worker on kit buildings, simulator 73–95% of the time, policy ≈ 2 ms
per step.

## Reference

`reference/residual_ppo_alexchilton.ipynb`: *Yes, RL Can Run a Building: Residual PPO*, a public Kaggle notebook
by another competitor (alexchilton). Not our code; kept for reference.

- **Method:** PPO learns a bounded correction added to a hand rule (the public per-zone PI controller `zt` plus an
  off-hours rule): `action = clip(rule_action + correction, -1, 1)`, last layer initialised to zero, so step 0 is the
  rule. Shared small nets per zone, per AHU and for the plant (`skynet` package).
- **Its public scores:** 0.01109 on the round-2 board (the current simulator); our p6/p7 score 0.00921.
- **Its own findings we design around:** the PI integral cancels actuator residuals; warm-up timing and unit on/off
  were out of the residual's reach; RL on a CMA-tuned base never beat that base; checkpoints swing (judge on many
  held-out buildings and on the worst climate, not one building).
- **Not runnable from the notebook alone:** its code and weights live in the Kaggle dataset
  `alexchilton/smart-buildings-residual-rl`.
