"""Improve a policy by differentiating its reward through the learned world model.

    python -m scout_rl.wm.train --name wm_v1 --init checkpoints/<run>/ckpt_N.npz
        [--seed 0] [--iterations 1500] [--fresh] [--force]

--fresh starts from untrained networks instead, i.e. from the bare trot generator; --init
then only supplies the gait settings and the observation normalizer.

Each iteration
  1. runs the current policy in the simulator for a few periods and stores them,
  2. updates the world model on the stored periods,
  3. imagines HORIZON periods from recent simulator states and follows the gradient of the
     imagined reward into the policy (no critic: the reward is dense and the horizon is
     about two strides past the servo delay).
Half of the simulated robots run the bare policy under the pushes of policy training; their
reward is the honest score that is logged. The others get action noise and hard pushes, so
that the model also knows what lies next to the policy's own path.

The run folder layout and the checkpoints are those of loco/train.py, so evaluate, stress,
play and the robot runtime load them. Metrics go to logs/<name>/metrics.jsonl.

A 4 GB GPU has room for this only in one contiguous pool; grown on demand, the pool gets
too fragmented for the largest block. Set
    XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.65
"""

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, replace
from functools import partial
from typing import NamedTuple

import warp as wp

wp.config.log_level = wp.LOG_WARNING  # no init banner or per-module "load ... took X ms" lines
wp.init()
import jax
import jax.numpy as jp
import optax

from scout_rl.loco import networks as nets
from scout_rl.loco.config import LocoConfig, PPOConfig, gait_from_ckpt
from scout_rl.loco.env import LocoState
from scout_rl.loco.train import CKPT_ROOT, LOG_ROOT, git_info, run_name
from scout_rl.wm import collect
from scout_rl.wm import model as wm
from scout_rl.wm.dream import Dream, DreamEnv
from scout_rl.wm.fit import fit_step, sample_windows


@dataclass(frozen=True)
class TrainConfig:
    name: str = ""
    init: str = ""
    fresh: bool = False
    seed: int = 0
    iterations: int = 1500

    # simulator
    n_envs: int = 1024
    env_steps: int = 8  # periods simulated per iteration
    buffer_steps: int = 600  # periods kept per env for the model
    action_noise: float = 0.6  # std of the noisiest env

    # world model
    warmup_updates: int = 3000  # on the first full buffer, before the policy moves
    model_updates: int = 4  # per iteration
    model_batch: int = 2048  # windows
    model_window: int = 8  # periods
    warmup_lr: float = 1e-3
    model_lr: float = 2e-4

    # policy
    horizon: int = 32  # periods imagined
    policy_updates: int = 4  # per iteration
    dreams: int = 1024  # per update
    start_snapshots: int = 16  # iterations whose robots dreams start from
    new_command_prob: float = 0.5  # dreams that begin with a command change
    dream_noise: float = 0.1  # action std while imagining
    gamma: float = 0.99
    policy_lr: float = 1e-4
    est_lr: float = 3e-4
    max_grad_norm: float = 1.0

    log_every: int = 10
    ckpt_every: int = 250


class TrainState(NamedTuple):
    policy: dict  # {"actor", "est"}
    policy_opt: tuple
    model: dict
    model_opt: tuple
    env: LocoState
    data: wm.Steps  # ring, (buffer_steps, n_envs, ...)
    starts: Dream  # ring, (start_snapshots, n_envs, ...)
    rng: jax.Array


class Trainer:
    def __init__(self, cfg: LocoConfig, tc: TrainConfig, params: dict, norm: dict):
        self.cfg, self.tc = cfg, tc
        self.env = collect.make_env(cfg, tc.n_envs)
        self.dreams = DreamEnv(self.env, cfg)
        self.norm = norm
        self.bound = PPOConfig()
        self.model_cfg = wm.ModelConfig()

        def adam(lr):
            return optax.chain(optax.clip_by_global_norm(tc.max_grad_norm), optax.adam(lr))

        # separate clipping: the estimator's gradient must not shrink the actor's
        self.policy_opt = {"actor": adam(tc.policy_lr), "est": adam(tc.est_lr)}
        self.model_opt = adam(tc.model_lr)
        self.warmup_opt = adam(tc.warmup_lr)

        n, dom = tc.n_envs, cfg.sim.domain
        self.honest = jp.arange(n) < n // 2
        rough = collect.Disturbance(action_noise=tc.action_noise)
        self.noise = tc.action_noise * jp.maximum(jp.linspace(-1.0, 1.0, n), 0.0)[:, None]
        interval = jp.where(self.honest, dom.push_interval_s, rough.push_interval_s)
        self.push_prob = (self.env.dt / interval)[:, None]
        self.push_speed = jp.where(self.honest, dom.push_vel_range, rough.push_speed)[:, None]
        self.initial_policy = {k: params[k] for k in ("actor", "est")}

    def simulate(self, policy: dict, env_state: LocoState, rng: jax.Array, steps: int):
        """-> (env state, Steps (steps, n, ...), honest score)."""
        n = self.tc.n_envs

        def one(state, key):
            k_act, k_do, k_dir = jax.random.split(key, 3)
            action, _ = nets.actor_forward(policy, self.norm, state.obs["actor"])
            action += self.noise * jax.random.normal(k_act, action.shape)
            kick = jax.random.uniform(k_dir, (n, 2), minval=-1.0, maxval=1.0) * self.push_speed
            kick *= jax.random.bernoulli(k_do, self.push_prob, (n, 1))
            state, record = collect.period(self.env, state, action, kick)
            return state, (record, state.reward, state.done)

        env_state, (data, reward, done) = jax.lax.scan(one, env_state, jax.random.split(rng, steps))
        score = {
            "sim/reward": jp.mean(reward, where=self.honest) / self.env.dt,
            "sim/falls_per_min": jp.mean(done, where=self.honest) * 60.0 / self.env.dt,
        }
        return env_state, data, score

    @partial(jax.jit, static_argnums=0)
    def begin(self, rng: jax.Array):
        """Robots spread over their episodes, and a first full buffer."""
        k_reset, k_age, k_run = jax.random.split(rng, 3)
        n = self.tc.n_envs
        state = jax.vmap(self.env.reset)(jax.random.split(k_reset, n))
        age = jax.random.randint(k_age, (n,), 0, self.cfg.episode_steps, jp.int32)
        state = state._replace(info={**state.info, "step": age})
        return self.simulate(self.initial_policy, state, k_run, self.tc.buffer_steps)

    @partial(jax.jit, static_argnums=(0, 4))
    def update_model(self, model, opt_state, data, warmup: bool, oldest, keys):
        """One gradient step per key."""
        opt = self.warmup_opt if warmup else self.model_opt

        def one(carry, key):
            window = sample_windows(
                key, data, self.tc.model_window + 1, self.tc.model_batch, oldest
            )
            model, opt_state, parts = fit_step(
                *carry, opt, self.model_cfg, window, self.env.ctrl.geo
            )
            return (model, opt_state), parts

        (model, opt_state), parts = jax.lax.scan(one, (model, opt_state), keys)
        return model, opt_state, {f"model/{k}": jp.mean(v) for k, v in parts.items()}

    def imagined_return(self, policy: dict, model: dict, dream: Dream, rng: jax.Array):
        """Discounted reward per second of one dream -> (value, metrics)."""
        tc = self.tc

        def one(carry, key):
            dream, alive = carry
            k_act, k_step = jax.random.split(key)
            mean, _ = nets.actor_forward(policy, self.norm, dream.info["hist"].reshape(-1))
            action = mean + tc.dream_noise * jax.random.normal(k_act, mean.shape)
            dream, out = self.dreams.step(model, dream, action, k_step)
            over = jp.maximum(jp.abs(mean) - self.bound.bound_soft, 0.0)
            reward = alive * out.reward
            return (dream, alive * (1.0 - out.fell)), (reward, jp.sum(jp.square(over)))

        keys = jax.random.split(rng, tc.horizon)
        (_, alive), (reward, bound) = jax.lax.scan(one, (dream, jp.ones(())), keys)
        weight = tc.gamma ** jp.arange(tc.horizon)
        value = jp.sum(weight * reward) / (jp.sum(weight) * self.env.dt)
        return value, {
            "dream/reward": jp.mean(reward) / self.env.dt,
            "dream/fell": 1.0 - alive,
            "policy/bound": jp.mean(bound),
        }

    def policy_loss(self, policy: dict, model: dict, batch: Dream, rng: jax.Array):
        n = len(batch.yaw)
        k_new, k_cmd, k_run = jax.random.split(rng, 3)
        changed = jax.vmap(self.dreams.new_command)(batch, jax.random.split(k_cmd, n))
        new = jax.random.bernoulli(k_new, self.tc.new_command_prob, (n,))
        info = {
            k: jax.vmap(jp.where)(new, changed.info[k], v) if k in ("cmd", "mode", "heading") else v
            for k, v in batch.info.items()
        }
        dreams = batch._replace(info=info)
        run = jax.vmap(self.imagined_return, (None, None, 0, 0))
        value, metrics = run(policy, model, dreams, jax.random.split(k_run, n))
        metrics = jax.tree_util.tree_map(jp.mean, metrics)
        # the estimator learns from simulated states only
        _, est = nets.actor_forward(policy, self.norm, batch.info["hist"].reshape(n, -1))
        est_loss = jp.mean(jp.square(est - batch.est))
        loss = -jp.mean(value) + self.bound.bound_coef * metrics["policy/bound"] + est_loss
        return loss, {**metrics, "policy/est_loss": est_loss}

    def update_policy(self, policy, opt_state, model, starts, rng):
        k_pick, k_loss = jax.random.split(rng)
        pick = jax.random.randint(k_pick, (self.tc.dreams,), 0, starts.yaw.size)
        batch = jax.tree_util.tree_map(lambda x: x.reshape(-1, *x.shape[2:])[pick], starts)
        grad, metrics = jax.grad(self.policy_loss, has_aux=True)(policy, model, batch, k_loss)
        policy, opt_state = dict(policy), dict(opt_state)
        for k, opt in self.policy_opt.items():
            step, opt_state[k] = opt.update(grad[k], opt_state[k])
            policy[k] = optax.apply_updates(policy[k], step)
        metrics["policy/grad_norm"] = optax.global_norm(grad["actor"])
        return policy, opt_state, metrics

    @partial(jax.jit, static_argnums=0, donate_argnums=1)
    def iteration(self, ts: TrainState, it: jax.Array):
        tc = self.tc
        rng, k_sim, k_model, k_policy = jax.random.split(ts.rng, 4)

        slot = it % tc.start_snapshots
        now = jax.vmap(self.dreams.start)(ts.env)
        starts = jax.tree_util.tree_map(lambda ring, x: ring.at[slot].set(x), ts.starts, now)
        env, new, metrics = self.simulate(ts.policy, ts.env, k_sim, tc.env_steps)
        at = (it * tc.env_steps) % tc.buffer_steps
        data = jax.tree_util.tree_map(
            lambda ring, x: jax.lax.dynamic_update_slice_in_dim(ring, x, at, axis=0), ts.data, new
        )
        oldest = (at + tc.env_steps) % tc.buffer_steps
        model, model_opt, m = self.update_model(
            ts.model, ts.model_opt, data, False, oldest, jax.random.split(k_model, tc.model_updates)
        )
        metrics |= m

        def one(carry, key):
            policy, opt_state, m = self.update_policy(*carry, model, starts, key)
            return (policy, opt_state), m

        (policy, policy_opt), m = jax.lax.scan(
            one, (ts.policy, ts.policy_opt), jax.random.split(k_policy, tc.policy_updates)
        )
        metrics |= jax.tree_util.tree_map(jp.mean, m)
        return TrainState(policy, policy_opt, model, model_opt, env, data, starts, rng), metrics

    def setup(self) -> TrainState:
        """Fill the buffer with the initial policy and fit the model to it."""
        tc = self.tc
        rng, k_begin, k_init, k_fit = jax.random.split(jax.random.PRNGKey(tc.seed), 4)
        env, data, score = self.begin(k_begin)
        print(f"initial policy: {_line(score)}", flush=True)
        model = wm.init(k_init, self.model_cfg, data, self.env.ctrl.geo)
        opt_state = self.warmup_opt.init(model["net"])
        for keys in jp.array_split(jax.random.split(k_fit, tc.warmup_updates), 6):
            model, opt_state, m = self.update_model(
                model, opt_state, data, True, jp.zeros((), jp.int32), keys
            )
            print(f"model warm-up: {_line(m)}", flush=True)
        now = jax.vmap(self.dreams.start)(env)
        starts = jax.tree_util.tree_map(
            lambda x: jp.repeat(x[None], tc.start_snapshots, axis=0), now
        )
        policy = jax.tree_util.tree_map(jp.array, self.initial_policy)
        policy_opt = {k: opt.init(policy[k]) for k, opt in self.policy_opt.items()}
        model_opt = self.model_opt.init(model["net"])
        return TrainState(policy, policy_opt, model, model_opt, env, data, starts, rng)


def _line(metrics: dict) -> str:
    return "  ".join(f"{k.split('/')[-1]} {float(v):.3g}" for k, v in metrics.items())


def train(cfg: LocoConfig, tc: TrainConfig) -> None:
    if tc.buffer_steps % tc.env_steps:
        raise ValueError("buffer_steps must be a multiple of env_steps")
    params, norm, _ = nets.load(tc.init)
    if tc.fresh:
        sizes = [params[k][0]["w"].shape[0] for k in ("est", "critic")]  # observation sizes
        outputs = [params[k][-1]["b"].size for k in ("actor", "est")]
        key = jax.random.fold_in(jax.random.PRNGKey(tc.seed), 1)
        params = nets.init_params(key, *sizes, *outputs, PPOConfig())
    logdir, ckpt_dir = os.path.join(LOG_ROOT, tc.name), os.path.join(CKPT_ROOT, tc.name)
    git = git_info()
    for d in (logdir, ckpt_dir):
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump({"loco": asdict(cfg), "wm": asdict(tc), "git": git}, f, indent=1, default=str)
    if git.get("dirty"):
        print(f"WARNING: {git['dirty']} uncommitted change(s) are not recorded", flush=True)

    t0 = time.time()
    trainer = Trainer(cfg, tc, params, norm)
    ts = trainer.setup()
    print(f"ready after {time.time() - t0:.0f} s; compiling the training step", flush=True)

    totals, last = {}, time.time()
    with open(os.path.join(logdir, "metrics.jsonl"), "w") as log:
        for it in range(tc.iterations):
            ts, m = trainer.iteration(ts, jp.asarray(it))
            totals = {k: totals.get(k, 0.0) + v for k, v in m.items()}
            steps = (tc.buffer_steps + (it + 1) * tc.env_steps) * tc.n_envs
            if (it + 1) % tc.log_every == 0:
                row = {k: float(v) / tc.log_every for k, v in totals.items()}
                now = time.time()
                row |= {"it": it + 1, "sim_steps": steps, "minutes": (now - t0) / 60}
                row["s_per_it"], last, totals = (now - last) / tc.log_every, now, {}
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(_line({"it": it + 1} | row), flush=True)
            if (it + 1) % tc.ckpt_every == 0 or it + 1 == tc.iterations:
                nets.save(
                    os.path.join(ckpt_dir, f"ckpt_{steps}.npz"),
                    {**params, **ts.policy},  # critic and action noise stay the initial ones
                    norm,
                    {
                        "steps": steps,
                        "obs_size": trainer.env.obs_size,
                        "action_size": trainer.env.action_size,
                    },
                )
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="run name, _s<seed> is appended")
    p.add_argument("--init", required=True, help="checkpoint to improve")
    p.add_argument("--fresh", action="store_true", help="start from untrained networks")
    p.add_argument("--force", action="store_true", help="reuse an existing run name")
    for field, kind in (("seed", int), ("iterations", int), ("horizon", int), ("policy_lr", float)):
        p.add_argument(
            f"--{field.replace('_', '-')}", type=kind, default=getattr(TrainConfig, field)
        )
    args = p.parse_args()
    if not os.path.isfile(args.init):
        p.error(f"--init {args.init}: no such checkpoint")
    name = run_name(p, args.name, args.seed, args.force)
    tc = replace(
        TrainConfig(),
        name=name,
        init=args.init,
        fresh=args.fresh,
        seed=args.seed,
        iterations=args.iterations,
        horizon=args.horizon,
        policy_lr=args.policy_lr,
    )
    train(gait_from_ckpt(LocoConfig(), args.init), tc)


if __name__ == "__main__":
    main()
