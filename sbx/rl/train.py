"""PPO for the residual on p12's targets (sbx/rl/residual.py). CPU only: the simulator is nearly all the cost.

    python -m sbx.rl.train --run smoke --split tune --workers 2 --n-steps 256 --total-steps 2048 --episode-steps 576

Design:
- Persistent rollout workers, one simulator each. A worker keeps its episode across updates; an episode is cut at
  --episode-steps (bootstrapped with the critic, not treated as terminal: the task has no terminal state) and the
  next scenario is drawn from the split, deep-cold weighted like the suite (sbx.scenarios.weights).
- Rewards are divided by a running std of the discounted return (one accumulator per worker).
- Joint Gaussian over all zone and building outputs; clipped PPO with a KL early stop.
- Every --save-every steps: results/rl/<run>/ckpt_<steps>.pt and eval_<steps>.json for sbx.evaluate.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

# One math thread per process (as in sbx.evaluate): unpinned, 16 workers ran 93 threads each at ~5 steps/s.
# Set before numpy is imported; spawned workers inherit the environment.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

from sbx import paths

P12 = paths.RESULTS / "m6_regime" / "params" / "tracked_mht5_m10.json"


def scenario_pool(splits: list[str] | None, patterns: list[str] | None) -> tuple[list[str], np.ndarray]:
    from sbx.scenarios import scenario_info, split_dirs, weights

    if splits:
        dirs = [d for sp in splits for d in split_dirs(sp)]
        if patterns:
            from fnmatch import fnmatch
            dirs = [d for d in dirs if any(fnmatch(paths.scenario_key(d), p) for p in patterns)]
    else:
        dirs = paths.discover(paths.TRAINING_SCENARIOS, patterns)
    if not dirs:
        raise SystemExit("no training scenarios")
    keys = [paths.scenario_key(d) for d in dirs]
    return [str(d) for d in dirs], weights(keys, scenario_info())


# ------------------------------------------------------------------------------------------------ worker
def worker_main(idx: int, conn, dirs: list[str], probs: np.ndarray, base_params: dict, episode_steps: int,
                seed: int, width: int) -> None:
    import torch

    from sbx.env import Sanitizer, load_env
    from sbx.rl.nets import ResidualNet
    from sbx.rl.residual import ResidualHBD

    torch.set_num_threads(1)
    rng = np.random.default_rng(seed + 1000 * idx)
    torch.manual_seed(seed + 1000 * idx)
    net = ResidualNet(width=width)
    state = {"env": None}

    def new_episode():
        d = dirs[rng.choice(len(dirs), p=probs)]
        env, meta, spec = load_env(Path(d), paths.KIT)
        obs, _ = env.reset()
        pol = ResidualHBD(meta, spec, base_params)
        state.update(env=env, pol=pol, san=Sanitizer(spec), obs=obs, t=0, ret=0.0, key=paths.scenario_key(Path(d)))

    def value_of(obs):
        zf, gf = state["pol"].features(obs)
        with torch.no_grad():
            return float(net(torch.from_numpy(zf)[None], torch.from_numpy(gf)[None])[2][0])

    while True:
        msg = conn.recv()
        if msg[0] == "stop":
            break
        _, weights, n_steps = msg
        net.load_state_dict(weights)
        pieces, episodes = [], []
        buf = None
        t0 = time.perf_counter()
        sim = 0.0
        for _ in range(n_steps):
            if state["env"] is None:
                new_episode()
                buf = None
            if buf is None:
                buf = {k: [] for k in ("zf", "gf", "zu", "gu", "logp", "v", "r")}
            pol, obs = state["pol"], state["obs"]
            zf, gf = pol.features(obs)
            with torch.no_grad():
                zt, gt = torch.from_numpy(zf)[None], torch.from_numpy(gf)[None]
                zm, gm, v = net(zt, gt)
                zu = zm + net.zone_log_std.exp() * torch.randn_like(zm)
                gu = gm + net.glob_log_std.exp() * torch.randn_like(gm)
                logp = net.log_prob(zm, gm, zu, gu)
            pol.rl_action = (zu[0].numpy().astype(float), gu[0].numpy().astype(float))
            action = state["san"](pol.get_action(obs))
            s0 = time.perf_counter()
            obs, reward, term, trunc, _ = state["env"].step(action)
            sim += time.perf_counter() - s0
            for k, x in (("zf", zf), ("gf", gf), ("zu", zu[0].numpy()), ("gu", gu[0].numpy()),
                         ("logp", float(logp[0])), ("v", float(v[0])), ("r", float(reward))):
                buf[k].append(x)
            state.update(obs=obs, t=state["t"] + 1, ret=state["ret"] + float(reward))
            if term or trunc or state["t"] >= episode_steps:
                pieces.append(_close(buf, value_of(obs), state["key"]))
                episodes.append({"scenario": state["key"], "steps": state["t"], "score": abs(state["ret"] / state["t"]),
                                 "fixes": dict(state["san"].fixes)})
                state["env"] = None
                buf = None
        if buf is not None and buf["r"]:
            pieces.append(_close(buf, value_of(state["obs"]), state["key"]))
        conn.send((pieces, episodes, {"wall": time.perf_counter() - t0, "sim": sim}))


def _close(buf: dict, end_value: float, key: str) -> dict:
    return {"zf": np.stack(buf["zf"]), "gf": np.stack(buf["gf"]), "zu": np.stack(buf["zu"]).astype(np.float32),
            "gu": np.stack(buf["gu"]).astype(np.float32), "logp": np.array(buf["logp"], np.float32),
            "v": np.array(buf["v"], np.float32), "r": np.array(buf["r"], np.float64), "end_value": end_value,
            "key": key}


# ------------------------------------------------------------------------------------------------ learner
class ReturnScale:
    """Running std of the discounted return, per worker stream (as in VecNormalize)."""

    def __init__(self, n: int, gamma: float):
        self.ret = np.zeros(n)
        self.gamma = gamma
        self.count, self.mean, self.m2 = 1e-4, 0.0, 0.0

    def update(self, worker: int, rewards: np.ndarray) -> None:
        for r in rewards:
            self.ret[worker] = self.ret[worker] * self.gamma + r
            self.count += 1
            d = self.ret[worker] - self.mean
            self.mean += d / self.count
            self.m2 += d * (self.ret[worker] - self.mean)

    def reset(self, worker: int) -> None:
        self.ret[worker] = 0.0

    @property
    def std(self) -> float:
        return float(np.sqrt(self.m2 / self.count)) + 1e-8 if self.count > 10 else 1.0


def gae(r: np.ndarray, v: np.ndarray, end_value: float, gamma: float, lam: float) -> tuple[np.ndarray, np.ndarray]:
    adv = np.zeros_like(r)
    last = 0.0
    for t in range(len(r) - 1, -1, -1):
        nxt = end_value if t == len(r) - 1 else v[t + 1]
        delta = r[t] + gamma * nxt - v[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + v


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--base", type=Path, default=P12, help="base controller params (default: p12)")
    ap.add_argument("--split", nargs="*", default=["tune"])
    ap.add_argument("--scenarios", nargs="*", default=None, help="glob filter on 'building/weather'")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-steps", type=int, default=512, help="steps per worker per update")
    ap.add_argument("--total-steps", type=int, default=2_000_000)
    ap.add_argument("--episode-steps", type=int, default=2016, help="cut episodes here (7 days)")
    ap.add_argument("--gamma", type=float, default=0.997)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--minibatch-chunks", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--target-kl", type=float, default=0.05)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--save-every", type=int, default=100_000)
    ap.add_argument("--lr-final", type=float, default=None, help="decay the lr linearly to this by --total-steps")
    ap.add_argument("--max-hours", type=float, default=None, help="stop after this wall time, saving a checkpoint")
    ap.add_argument("--init", type=Path, default=None, help="start from this checkpoint")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--learner-threads", type=int, default=4)
    a = ap.parse_args(argv)

    import torch

    from sbx.rl.nets import ResidualNet, load, save
    from sbx.rl.policy import write_eval_json

    torch.set_num_threads(a.learner_threads)
    torch.manual_seed(a.seed)
    out = paths.RESULTS / "rl" / a.run
    out.mkdir(parents=True, exist_ok=True)
    base_params = json.loads(a.base.read_text())
    base_params = base_params.get("params", base_params)
    dirs, probs = scenario_pool(a.split or None, a.scenarios)
    (out / "config.json").write_text(json.dumps({**vars(a), "base": str(a.base), "init": str(a.init) if a.init else None,
                                                 "n_scenarios": len(dirs)}, indent=1))
    print(f"{len(dirs)} scenarios, {a.workers} workers x {a.n_steps} steps/update -> {out}", flush=True)

    if a.init:
        net, _ = load(a.init)
        net.train()
    else:
        net = ResidualNet(width=a.width)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    scale = ReturnScale(a.workers, a.gamma)

    ctx = mp.get_context("spawn")
    conns, procs = [], []
    for i in range(a.workers):
        parent, child = ctx.Pipe()
        p = ctx.Process(target=worker_main, args=(i, child, dirs, probs, base_params, a.episode_steps, a.seed, a.width),
                        daemon=True)
        p.start()
        conns.append(parent)
        procs.append(p)

    import signal

    def _term(*_):  # kill <trainer> must also stop its workers: run the finally block below
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, _term)

    log = (out / "train.jsonl").open("a")
    steps, next_save, update = 0, a.save_every, 0
    t_start = time.perf_counter()
    try:
        while steps < a.total_steps:
            if a.lr_final is not None:
                frac = min(steps / a.total_steps, 1.0)
                for group in opt.param_groups:
                    group["lr"] = a.lr + frac * (a.lr_final - a.lr)
            weights = {k: v.detach().clone() for k, v in net.state_dict().items()}
            for c in conns:
                c.send(("rollout", weights, a.n_steps))
            results = [c.recv() for c in conns]
            t_upd = time.perf_counter()

            # returns, advantages, chunks
            chunks, episodes, sim = [], [], 0.0
            raw_r = []
            for w, (pieces, eps, timing) in enumerate(results):
                episodes += eps
                sim = max(sim, timing["sim"] / max(timing["wall"], 1e-9))
                for pc in pieces:
                    scale.update(w, pc["r"])
                    raw_r.append(pc["r"])
                for pc in pieces:
                    r = pc["r"] / scale.std
                    adv, ret = gae(r, pc["v"].astype(np.float64), pc["end_value"], a.gamma, a.lam)
                    n = len(r)
                    for s in range(0, n, a.chunk):
                        e = min(n, s + a.chunk)
                        chunks.append({k: torch.from_numpy(np.ascontiguousarray(pc[k][s:e]))
                                       for k in ("zf", "gf", "zu", "gu", "logp")}
                                      | {"adv": torch.from_numpy(adv[s:e].astype(np.float32)),
                                         "ret": torch.from_numpy(ret[s:e].astype(np.float32))})
                if eps:
                    scale.reset(w)
            all_adv = torch.cat([c["adv"] for c in chunks])
            mu, sd = all_adv.mean(), all_adv.std() + 1e-8
            n_total = len(all_adv)

            stats = {"pi": 0.0, "vf": 0.0, "kl": 0.0, "clipfrac": 0.0, "n": 0}
            stop = False
            for epoch in range(a.epochs):
                order = np.random.permutation(len(chunks))
                for b in range(0, len(order), a.minibatch_chunks):
                    batch = [chunks[i] for i in order[b:b + a.minibatch_chunks]]
                    m = sum(len(c["adv"]) for c in batch)
                    opt.zero_grad()
                    kl_sum = 0.0
                    for c in batch:
                        zm, gm, v = net(c["zf"], c["gf"])
                        logp = net.log_prob(zm, gm, c["zu"], c["gu"])
                        ratio = (logp - c["logp"]).exp()
                        adv = (c["adv"] - mu) / sd
                        pi = -torch.min(ratio * adv, ratio.clamp(1 - a.clip, 1 + a.clip) * adv).sum()
                        vf = ((v - c["ret"]) ** 2).sum()
                        ((pi + a.vf_coef * vf) / m).backward()
                        with torch.no_grad():
                            lr_ = logp - c["logp"]
                            kl_sum += float(((lr_.exp() - 1) - lr_).sum())
                            stats["clipfrac"] += float(((ratio - 1).abs() > a.clip).float().sum())
                            stats["pi"] += float(pi)
                            stats["vf"] += float(vf)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
                    stats["kl"] += kl_sum
                    stats["n"] += m
                    if kl_sum / m > a.target_kl:
                        stop = True
                        break
                if stop:
                    break

            steps += n_total
            update += 1
            n = max(stats["n"], 1)
            rec = {"update": update, "steps": steps, "epochs_done": epoch + 1, "early_stop": stop,
                   "reward_mean": float(np.concatenate(raw_r).mean()), "ret_std": scale.std,
                   "pi_loss": stats["pi"] / n, "vf_loss": stats["vf"] / n, "kl": stats["kl"] / n,
                   "clipfrac": stats["clipfrac"] / n,
                   "zone_std": net.zone_log_std.exp().tolist(), "glob_std": net.glob_log_std.exp().tolist(),
                   "sim_share": sim, "lr": opt.param_groups[0]["lr"], "update_s": time.perf_counter() - t_upd,
                   "sps": steps / (time.perf_counter() - t_start), "episodes": episodes}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            ep = " ".join(f"{e['scenario']}={e['score']:.5f}" for e in episodes)
            print(f"upd {update} steps {steps} r={rec['reward_mean']:.5f} kl={rec['kl']:.4f} clip={rec['clipfrac']:.3f} "
                  f"vf={rec['vf_loss']:.3f} sps={rec['sps']:.1f} upd={rec['update_s']:.1f}s {ep}", flush=True)
            out_of_time = a.max_hours is not None and time.perf_counter() - t_start > a.max_hours * 3600
            if steps >= next_save or steps >= a.total_steps or out_of_time:
                ck = out / f"ckpt_{steps}.pt"
                save(ck, net, {"base_params": base_params, "steps": steps, "args": {k: str(v) for k, v in vars(a).items()}})
                write_eval_json(out / f"eval_{steps}.json", ck)
                while next_save <= steps:
                    next_save += a.save_every
            if out_of_time:
                print(f"time limit ({a.max_hours} h) reached at {steps} steps", flush=True)
                break
    finally:
        for c in conns:
            try:
                c.send(("stop",))
            except Exception:
                pass
        for p in procs:  # workers may be mid-rollout and never read "stop": end them all, then wait
            p.terminate()
        for p in procs:
            p.join(timeout=10)
        log.close()


if __name__ == "__main__":
    main()
