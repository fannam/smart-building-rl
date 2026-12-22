# Approach B: reinforcement learning

Two learners share one residual on the controller's own targets:

1. **PPO, one decision every 5 minutes (Dec 14-15): failed.** Gate was ≥ +1% over p12 on val. 304k steps: −0.26% (val
   56 × 7 d). 3.78M steps on Vertex: −0.56% (14 val scenarios × 7 d, 0/14 wins). Cause: exploration noise (std ≈ 0.3
   every step) costs 49-67% of p12's score, 0.1 still costs 12-15%, and the best lever moves it by a fraction of a
   percent, so PPO learned to protect against its own noise. More steps do not fix that.
2. **One decision per evening on p23 (Dec 22, `daily.py`): pass mark missed**, +0.10% on unseen buildings (needed +0.3%).
   See the next section.

## Daily decision on p23 (`daily.py`)

The simulator is deterministic, so instead of adding noise, whole rollouts with a fixed residual ("arm") are compared
with p23 on the same day of the same building. A working day runs from 11 h before the start of comfort to the next such
moment. A ridge regression predicts each arm's relative gain from the 20 building inputs known at that moment; the policy
takes the best arm if its predicted gain is positive, else p23. No zone shifts: nearly every constant one lost on p12.

| Command | What |
|---|---|
| `bash results/rl_daily.sh` | collect: 24 `tune` scenarios × (p23 + 6 arms), 4 working days each; resumable |
| `python -m sbx.rl.daily fit --out results/rl/daily1` | gain on buildings left out of the fit, the ceiling (best arm known afterwards), the best fixed arm; writes `model.json` |

**Pass mark, set before any result:** at least +0.3% plain on left-out buildings, and better than the best fixed arm
chosen the same way. Then the same on `val`, and only then the 30-day kit and a build.

**Result (24 `tune` weeks, 96 days, 17 buildings):** learned **+0.10%** on unseen buildings (90% interval over buildings
−0.7 to +0.9), best fixed arm −0.02%; not taken to `val`. The best arm of each day, known only afterwards, would give
+1.96%, so there is something to choose, but the evening's inputs hardly predict it. Every day the same arm: lead ×0.71
+0.25%, ×0.5 −0.19%, ×1.41 −0.41%, ×2 −1.13%, comfort ×0.71 −0.88%, water +8 K −0.12%. A ridge penalty of 100 instead of
10 shows +0.32%, but it was looked up afterwards (1: +0.02, 30: +0.16, 300: +0.13) and is not evidence.

## The residual and the PPO learner

| File | What |
|---|---|
| `residual.py` | `ResidualHBD`: p12 (`TrackedRegimeHBD` + `tracked_mht5_m10.json`) plus a residual on its own targets: per-zone shift of the lower and upper limit (±1 K, engaged hours only), building-wide hot-water target (±8 K), dispatch comfort weight (×½..×2), warm-up lead (×½..×2). Zero action = p12 bit-exactly. `ResidualMixin` puts the same residual on any later controller. `features()` = 12 per-zone + 20 building inputs. |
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
SBX_SLOW=1 .venv/bin/python -m pytest -q tests/test_rl_daily.py         # zero arm == p23, lead arms, learner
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
