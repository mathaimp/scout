"""PPO for the Phase-2 locomotion env (asymmetric actor-critic + estimator).

    python -m scout_rl.loco.train --name loco_v1 [--seed 0] [--steps 200000000]
        [--wandb-mode online|offline|disabled] [--wandb-project scout_rl] [--force]
        [--init checkpoints/<run>/ckpt_N.npz] [--terrain]

--terrain trains on the generated rough terrain (sim/terrain.py) instead of
the plane; its map is seeded with --seed, so each seed sees a different map.
Each env climbs the terrain levels by a curriculum (CurriculumConfig; the
mean level is logged), and the critic also sees ground heights around the feet.

--init starts from a checkpoint's networks (actor, critic, estimator,
action noise) and observation normalizer, as a new run: fresh optimizer,
step count from 0 (fine-tuning, or restarting a crashed run). If only the
critic's input changed (a plane checkpoint into a --terrain run) the critic
and its normalizer start fresh.

The run is <name>_s<seed> (loco_v1_s0; a name already ending in _s<seed> is
kept). Refuses to start if the run exists (--force to reuse it) or if the
name ends in a different seed. Folders (relative to scout_rl/):
    logs/<name>/         config.json, wandb/
    checkpoints/<name>/  ckpt_<steps>.npz, config.json (a copy, so the
                         folder is self-describing when copied around)

Metrics stream live to Weights & Biases (run name = <name>); the
console prints a summary line (with ETA) every log_every iterations, under a
progress bar when running in a terminal.

rsl_rl-style PPO: adaptive learning rate from the KL of each minibatch,
clipped value loss, time-out bootstrapping from the final critic obs.
The estimator's supervised loss is optimized jointly.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, replace

import numpy as np
import warp as wp

wp.config.quiet = True  # no init banner or per-module "load ... took X ms" lines
wp.init()
import jax
import jax.numpy as jp
import optax
from tqdm import tqdm

from scout_rl.loco import networks as nets
from scout_rl.loco.config import LocoConfig, PPOConfig
from scout_rl.loco.env import LocoEnv

LOG_2PI = float(np.log(2.0 * np.pi))
LOG_ROOT, CKPT_ROOT = "logs", "checkpoints"


# metric -> dashboard section ("rew/*" per-term rewards keep their prefix)
_SECTIONS = {
    "reward": "env",
    "done_rate": "env",
    "trunc_rate": "env",
    "ends": "env",
    "track_lin": "env",
    "level": "env",
    "value": "ppo",
    "std": "ppo",
    "pg": "ppo",
    "v_loss": "ppo",
    "entropy": "ppo",
    "est_loss": "ppo",
    "bound": "ppo",
    "kl": "ppo",
    "clip_frac": "ppo",
    "loss": "ppo",
    "grad_norm": "ppo",
    "lr": "ppo",
    "sps": "perf",
}


class WandbLogger:
    """Streams training metrics to Weights & Biases, live during training."""

    def __init__(self, cfg: LocoConfig, ppo: PPOConfig, logdir: str, git: dict):
        import wandb

        self._wandb = wandb
        wandb.init(
            project=ppo.wandb_project,
            entity=ppo.wandb_entity or None,
            name=ppo.name,
            dir=logdir,
            mode=ppo.wandb_mode,
            config={"loco": asdict(cfg), "ppo": asdict(ppo), "git": git},
        )
        if wandb.run is not None and ppo.wandb_mode == "online":
            print(f"wandb: {wandb.run.url}", flush=True)

    def log(self, step, metrics):
        named = {
            k if "/" in k else f"{_SECTIONS.get(k, 'misc')}/{k}": v for k, v in metrics.items()
        }
        self._wandb.log(named, step=step)

    def finish(self, ok=True):
        self._wandb.finish(exit_code=0 if ok else 1)


def git_info() -> dict:
    """Commit + branch of the code being trained; dirty = number of changed /
    untracked files (their contents are not recorded: commit before training)."""

    def git(*a):
        return subprocess.run(
            ["git", *a],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    try:
        return {
            "commit": git("rev-parse", "HEAD"),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": len(git("status", "--porcelain").splitlines()),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None}


def log_prob(a, mean, log_std):
    z = (a - mean) / jp.exp(log_std)
    return jp.sum(-0.5 * z**2 - log_std - 0.5 * LOG_2PI, axis=-1)


def load_init(path, params, norm):
    """Networks + normalizer from a checkpoint; every array must match the
    shape of the freshly built ones (else the obs / network layout changed),
    except a critic whose input size changed: that one starts fresh."""
    if not os.path.isfile(path):
        raise SystemExit(f"--init {path}: no such checkpoint")
    p_init, n_init, meta = nets.load(path)
    if np.shape(n_init["critic"]["mean"]) != np.shape(norm["critic"]["mean"]):
        print(
            f"--init: critic input {np.shape(n_init['critic']['mean'])[0]} -> "
            f"{np.shape(norm['critic']['mean'])[0]}: fresh critic",
            flush=True,
        )
        p_init, n_init = (
            {**p_init, "critic": params["critic"]},
            {**n_init, "critic": norm["critic"]},
        )
    for what, new, old in (("params", params, p_init), ("norm", norm, n_init)):
        a, b = (
            jax.tree_util.tree_flatten_with_path(new)[0],
            jax.tree_util.tree_flatten_with_path(old)[0],
        )
        shapes_new = {jax.tree_util.keystr(k): np.shape(v) for k, v in a}
        shapes_old = {jax.tree_util.keystr(k): np.shape(v) for k, v in b}
        if shapes_new != shapes_old:
            diff = sorted(
                k
                for k in shapes_new.keys() | shapes_old.keys()
                if shapes_new.get(k) != shapes_old.get(k)
            )
            raise SystemExit(
                f"--init {path}: {what} do not match this code's networks, e.g. "
                + ", ".join(f"{k} {shapes_old.get(k)} vs {shapes_new.get(k)}" for k in diff[:3])
            )

    def cast(new, old):
        return jax.tree_util.tree_map(lambda x, y: jp.asarray(y, x.dtype), new, old)

    return cast(params, p_init), cast(norm, n_init), meta


def train(cfg: LocoConfig, ppo: PPOConfig):
    n, T = ppo.n_envs, ppo.unroll
    env = LocoEnv(cfg, n)
    env_reset = jax.vmap(env.reset)
    env_step = jax.vmap(env.step)

    rng = jax.random.PRNGKey(ppo.seed)
    rng, k_p, k_e = jax.random.split(rng, 3)
    params = nets.init_params(
        k_p, env.obs_size, env.critic_size, env.action_size, env.est_size, ppo
    )
    norm = {"actor": nets.norm_init(env.obs_size), "critic": nets.norm_init(env.critic_size)}

    logdir, ckpt_dir = os.path.join(LOG_ROOT, ppo.name), os.path.join(CKPT_ROOT, ppo.name)
    if ppo.init:  # before anything is written: a bad --init leaves no run behind
        try:
            params, norm, meta = load_init(ppo.init, params, norm)
        except SystemExit:
            if os.path.isdir(logdir) and not os.listdir(logdir):
                os.rmdir(logdir)  # the empty folder run_name() claimed
            raise
        print(f"init from {ppo.init} ({meta.get('steps', 0) / 1e6:.0f}M steps)", flush=True)

    git = git_info()
    for d in (logdir, ckpt_dir):
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(
                {"loco": asdict(cfg), "ppo": asdict(ppo), "git": git}, f, indent=1, default=str
            )
    if git.get("commit"):
        print(f"code: {git['commit'][:7]} ({git['branch']})", flush=True)
        if git["dirty"]:
            print(
                f"WARNING: {git['dirty']} uncommitted change(s): config.json records the commit only",
                flush=True,
            )
    tty = sys.stderr.isatty()  # before wandb redirects stderr into a pipe
    logger = WandbLogger(cfg, ppo, logdir, git)
    opt = optax.chain(
        optax.clip_by_global_norm(ppo.max_grad_norm),
        optax.inject_hyperparams(optax.adam)(learning_rate=ppo.init_lr if ppo.init else ppo.lr),
    )
    opt_state = opt.init(params)
    state = jax.jit(env_reset)(jax.random.split(k_e, n))
    # desynchronize episodes: falls are rare, so without this every env
    # times out on the same step forever (whole batches of ramp-up data)
    info = dict(state.info)
    info["step"] = jax.random.randint(k_e, (n,), 0, cfg.episode_steps, jp.int32)
    state = state._replace(info=info)

    # ------------------------------------------------------------ rollout
    def rollout(params, norm, state, rng):
        def one(carry, _):
            state, rng = carry
            rng, k = jax.random.split(rng)
            obs = state.obs
            mean, _ = nets.actor_forward(params, norm, obs["actor"])
            log_std = jp.maximum(params["log_std"], jp.log(0.05))
            action = mean + jp.exp(log_std) * jax.random.normal(k, mean.shape)
            value = nets.critic_forward(params, norm, obs["critic"])
            nxt = env_step(state, action)
            tr = {
                "actor": obs["actor"],
                "critic": obs["critic"],
                "est": obs["est"],
                "action": action,
                "logp": log_prob(action, mean, log_std),
                "value": value,
                "mean": mean,
                "reward": nxt.reward,
                "done": nxt.done,
                "trunc": nxt.truncation,
                "final_critic": nxt.info["final_critic"],
                "rewards": nxt.info["rewards"],
                "cmd": nxt.info["cmd_s"],
            }
            return (nxt, rng), tr

        (state, rng), batch = jax.lax.scan(one, (state, rng), None, length=T)
        return state, rng, batch

    # ------------------------------------------------------------ gae
    def gae(params, norm, batch, last_critic):
        v = batch["value"]
        v_last = nets.critic_forward(params, norm, last_critic)
        v_next_obs = jp.concatenate([v[1:], v_last[None]], 0)
        v_final = nets.critic_forward(params, norm, batch["final_critic"])
        done = batch["done"].astype(jp.float32)
        trunc = batch["trunc"].astype(jp.float32)
        # terminal: 0; time-out: value of the pre-reset state; else next obs
        v_next = jp.where(batch["trunc"], v_final, v_next_obs) * (1.0 - done)
        delta = batch["reward"] + ppo.gamma * v_next - v
        cont = 1.0 - jp.maximum(done, trunc)

        def back(adv, x):
            d, c = x
            adv = d + ppo.gamma * ppo.lam * c * adv
            return adv, adv

        _, adv = jax.lax.scan(back, jp.zeros(n), (delta[::-1], cont[::-1]))
        adv = adv[::-1]
        return adv, adv + v

    # ------------------------------------------------------------ update
    def loss_fn(params, norm, mb):
        mean, est = nets.actor_forward(params, norm, mb["actor"])
        log_std = jp.maximum(params["log_std"], jp.log(0.05))
        logp = log_prob(mb["action"], mean, log_std)
        ratio = jp.exp(logp - mb["logp"])
        adv = (mb["adv"] - mb["adv"].mean()) / (mb["adv"].std() + 1e-8)
        pg = -jp.mean(jp.minimum(ratio * adv, jp.clip(ratio, 1 - ppo.clip, 1 + ppo.clip) * adv))
        value = nets.critic_forward(params, norm, mb["critic"])
        v_clip = mb["value"] + jp.clip(value - mb["value"], -ppo.clip, ppo.clip)
        v_loss = jp.mean(jp.maximum(jp.square(value - mb["ret"]), jp.square(v_clip - mb["ret"])))
        entropy = jp.sum(log_std + 0.5 * (LOG_2PI + 1.0))
        est_loss = jp.mean(jp.square(est - mb["est"]))
        over = jp.maximum(jp.abs(mean) - ppo.bound_soft, 0.0)
        bound = jp.mean(jp.sum(jp.square(over), -1))
        loss = (
            pg
            + ppo.value_coef * v_loss
            - ppo.entropy_coef * entropy
            + ppo.est_coef * est_loss
            + ppo.bound_coef * bound
        )
        # exact KL(old || new) for diagonal Gaussians (drives the lr schedule)
        old_ls = mb["log_std"]
        kl = jp.mean(
            jp.sum(
                log_std
                - old_ls
                + (jp.exp(2 * old_ls) + jp.square(mb["mean"] - mean)) / (2 * jp.exp(2 * log_std))
                - 0.5,
                axis=-1,
            )
        )
        return loss, {
            "pg": pg,
            "v_loss": v_loss,
            "entropy": entropy,
            "est_loss": est_loss,
            "bound": bound,
            "kl": kl,
            "clip_frac": jp.mean(jp.abs(ratio - 1) > ppo.clip),
        }

    def update(params, opt_state, norm, batch, adv, ret, rng):
        flat = {
            k: batch[k].reshape(T * n, *batch[k].shape[2:])
            for k in ("actor", "critic", "est", "action", "logp", "value", "mean")
        }
        flat["adv"], flat["ret"] = adv.reshape(-1), ret.reshape(-1)
        # state-independent std: the rollout's log_std is the pre-update one
        flat["log_std"] = jp.broadcast_to(
            jp.maximum(params["log_std"], jp.log(0.05)), flat["mean"].shape
        )
        mb_size = (T * n) // ppo.minibatches

        def epoch(carry, k):
            def mb_step(carry, idx):
                params, opt_state = carry
                mb = {key: v[idx] for key, v in flat.items()}
                (loss, m), g = jax.value_and_grad(loss_fn, has_aux=True)(params, norm, mb)
                # adaptive lr (rsl_rl): shrink on high KL, grow on low
                inj = opt_state[1]
                lr = inj.hyperparams["learning_rate"]
                lr = jp.where(
                    m["kl"] > 2 * ppo.desired_kl,
                    lr / 1.5,
                    jp.where(m["kl"] < 0.5 * ppo.desired_kl, lr * 1.5, lr),
                )
                lr = jp.clip(lr, ppo.lr_min, ppo.lr_max)
                opt_state = (
                    opt_state[0],
                    inj._replace(hyperparams={**inj.hyperparams, "learning_rate": lr}),
                )
                upd, opt_state = opt.update(g, opt_state, params)
                params = optax.apply_updates(params, upd)
                m["loss"], m["grad_norm"], m["lr"] = loss, optax.global_norm(g), lr
                return (params, opt_state), m

            perm = jax.random.permutation(k, T * n)[: mb_size * ppo.minibatches]
            return jax.lax.scan(mb_step, carry, perm.reshape(ppo.minibatches, mb_size))

        (params, opt_state), m = jax.lax.scan(
            epoch, (params, opt_state), jax.random.split(rng, ppo.epochs)
        )
        return params, opt_state, jax.tree_util.tree_map(jp.mean, m)

    @jax.jit
    def iteration(params, opt_state, norm, state, rng):
        state, rng, batch = rollout(params, norm, state, rng)
        adv, ret = gae(params, norm, batch, state.obs["critic"])
        rng, k = jax.random.split(rng)
        params, opt_state, m = update(params, opt_state, norm, batch, adv, ret, k)
        norm = {
            "actor": nets.norm_update(norm["actor"], batch["actor"]),
            "critic": nets.norm_update(norm["critic"], batch["critic"]),
        }
        ends = jp.maximum(batch["done"], batch["trunc"]).astype(jp.float32)
        m.update(
            {
                "reward": jp.mean(batch["reward"]),
                "done_rate": jp.mean(batch["done"]),
                "trunc_rate": jp.mean(batch["trunc"]),
                "value": jp.mean(batch["value"]),
                "std": jp.mean(jp.exp(params["log_std"])),
                "ends": jp.sum(ends),
            }
        )
        if env.curriculum:
            m["level"] = jp.mean(state.info["level"].astype(jp.float32))
        w = cfg.rewards
        for k_, v in batch["rewards"].items():
            m[f"rew/{k_}"] = jp.mean(v) * w[k_] * (1.0 if k_ == "termination" else env.dt)
        return params, opt_state, norm, state, rng, m

    # ------------------------------------------------------------ loop
    iters = max(ppo.total_steps // (T * n), 1)
    print(f"run {ppo.name} (logs {logdir}, checkpoints {ckpt_dir})", flush=True)
    print(
        f"{iters} iterations x {T} steps x {n} envs "
        f"(obs {env.obs_size}, critic {env.critic_size}, action {env.action_size})",
        flush=True,
    )
    print("compiling (a few minutes)...", flush=True)
    t0 = last = time.time()
    ok = False
    # env steps, on stderr; hidden when stderr is not a terminal (nohup /
    # `2>&1 | tee`), the summary lines carry the ETA there. Opened after the
    # first iteration so the JIT compile does not skew the rate.
    bar = None
    try:
        for it in range(iters):
            params, opt_state, norm, state, rng, m = iteration(params, opt_state, norm, state, rng)
            steps = (it + 1) * T * n
            if bar is None:
                bar = tqdm(
                    total=iters * T * n,
                    initial=steps,
                    unit="step",
                    unit_scale=True,
                    mininterval=2.0,
                    dynamic_ncols=True,
                    disable=not tty,
                )
            else:
                bar.update(T * n)
            if it % ppo.log_every == 0 or it == iters - 1:
                m = {k: float(v) for k, v in jax.device_get(m).items()}
                now = time.time()
                m["sps"] = (ppo.log_every * T * n) / (now - last) if it else 0.0
                m["track_lin"] = m["rew/track_lin"] / (cfg.rewards["track_lin"] * env.dt)
                last = now
                logger.log(steps, m)
                eta = (iters * T * n - steps) / m["sps"] if m["sps"] else float("nan")
                tqdm.write(
                    f"it {it:5d}  steps {steps / 1e6:7.1f}M  sps {m['sps']:7.0f}  rew {m['reward']:.4f}  "
                    f"done {m['done_rate']:.4f}  track {m['track_lin']:.3f}  "
                    f"std {m['std']:.3f}  kl {m['kl']:.4f}  lr {m['lr']:.1e}  v {m['v_loss']:.4f}  "
                    f"est {m['est_loss']:.4f}  bound {m['bound']:.3f}  "
                    + (f"level {m['level']:.2f}  " if "level" in m else "")
                    + f"{100 * steps / (iters * T * n):5.1f}%  ETA {_hms(eta)}"
                )
                sys.stdout.flush()  # tqdm.write does not flush (pipes / nohup)
            if (it + 1) % ppo.ckpt_every == 0 or it == iters - 1:
                nets.save(
                    os.path.join(ckpt_dir, f"ckpt_{steps}.npz"),
                    params,
                    norm,
                    {"steps": steps, "obs_size": env.obs_size, "action_size": env.action_size},
                )
        if bar is not None:
            bar.close()
        print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
        ok = True
    finally:
        if bar is not None:
            bar.close()  # no-op if already closed
        logger.finish(ok)  # crashed / interrupted runs show as failed in wandb


def _hms(s):
    if not np.isfinite(s):
        return "--"
    h, mnt = divmod(int(s) // 60, 60)
    return f"{h}h{mnt:02d}m" if h else f"{mnt}m{int(s) % 60:02d}s"


def run_name(p, name, seed, force):
    """<name>_s<seed>; refuses a name for another seed or one already used
    (two seeds launched into one logdir silently overwrote each other)."""
    m = re.search(r"_s(\d+)$", name)
    if m and int(m.group(1)) != seed:
        p.error(f"--name {name} ends in seed {m.group(1)} but --seed is {seed}")
    if not m:
        name = f"{name}_s{seed}"
    if force:
        return name
    dirs = (os.path.join(LOG_ROOT, name), os.path.join(CKPT_ROOT, name))
    try:
        if any(os.path.exists(d) for d in dirs):
            raise FileExistsError
        os.makedirs(dirs[0])  # claim it now: a second launch seconds later fails here
    except FileExistsError:
        p.error(
            f"run {name} already exists ({' / '.join(dirs)}); pick another --name or pass --force"
        )
    return name


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--name", default="", help="run name, _s<seed> is appended (default loco_<timestamp>)"
    )
    p.add_argument("--steps", type=int, default=PPOConfig.total_steps)
    p.add_argument("--envs", type=int, default=PPOConfig.n_envs)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--wandb-mode", choices=["online", "offline", "disabled"], default=PPOConfig.wandb_mode
    )
    p.add_argument("--wandb-project", default=PPOConfig.wandb_project)
    p.add_argument("--wandb-entity", default=PPOConfig.wandb_entity)
    p.add_argument(
        "--force", action="store_true", help="reuse an existing run name (overwrites its files)"
    )
    p.add_argument("--init", default="", help="start from this checkpoint's networks + normalizer")
    p.add_argument(
        "--terrain", action="store_true", help="train on the rough terrain (map seeded with --seed)"
    )
    args = p.parse_args()
    if args.init and not os.path.isfile(args.init):
        p.error(f"--init {args.init}: no such checkpoint")
    name = run_name(p, args.name or time.strftime("loco_%Y%m%d_%H%M%S"), args.seed, args.force)
    ppo = replace(
        PPOConfig(),
        name=name,
        total_steps=args.steps,
        n_envs=args.envs,
        seed=args.seed,
        init=args.init,
        wandb_mode=args.wandb_mode,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
    )
    cfg = LocoConfig()
    if args.terrain:
        from scout_rl.sim.config import TerrainConfig

        cfg = replace(cfg, sim=replace(cfg.sim, terrain=TerrainConfig(seed=args.seed)))
    train(cfg, ppo)


if __name__ == "__main__":
    main()
