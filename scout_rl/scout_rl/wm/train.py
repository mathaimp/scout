"""Improve a policy by differentiating its reward through the learned world model.

    python -m scout_rl.wm.train --name wm_v1 --init checkpoints/<run>/ckpt_N.npz
        [--seed 0] [--iterations 1500] [--set rewards.feet_slip=-0.3] [--fresh] [--force]

--fresh starts from untrained networks instead, i.e. from the bare trot generator; --init
then only supplies the gait settings and the observation normalizer.

Each iteration
  1. runs the current policy in the simulator for a few periods and stores them,
  2. updates the world model on the stored periods,
  3. imagines `horizon` periods from recent simulator states, along what those robots went
     through next (wm/dream.py), and follows the gradient of the imagined reward into the
     policy. There is no critic: the reward is dense and the horizon is over a stride
     longer than the servo delay.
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

from scout_rl import constants as C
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
    command_s: tuple = (1.0, 5.0)  # s between commands; changes need more practice than cruising
    # the robots with noise and strong pushes can also be worse robots, so that the policy
    # still walks outside the usual ranges: calibration errors up to this multiple of the range
    offset_scale: float = 1.0
    # and transport delays from the shortest to the longest (s): a policy that only knows the
    # usual ones overreacts on a prompt robot and falls behind on a slow one. 0 keeps the end
    # of the usual range; the shortest must be at least one control period
    shortest_delay: float = 0.0
    longest_delay: float = 0.0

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
    dream_noise: float = 0.1  # action std while imagining
    gamma: float = 0.99
    policy_lr: float = 1e-4
    est_lr: float = 3e-4
    # both rates fall to this share of themselves along a cosine: at a constant rate the
    # policy keeps jittering around the best one
    lr_end: float = 1.0
    max_grad_norm: float = 1.0

    log_every: int = 10
    ckpt_every: int = 250


# reward terms logged as a root mean square, in the units of the scoreboard: name, number of
# squares the term adds up
LOGGED_TERMS = {
    "ang_vel_xy": ("wobble", 1),
    "lin_vel_z": ("vertical", 1),
    "joint_acc": ("joint_acc", C.NUM_JOINTS),
}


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
        low, high = cfg.sim.domain.action_delay_range_s
        longest = max(high, tc.longest_delay)
        # the simulator only keeps commands as long as its delay range asks for
        domain = replace(cfg.sim.domain, action_delay_range_s=(low, longest))
        env_cfg = replace(
            cfg,
            cmd=replace(cfg.cmd, resample_s=tc.command_s),
            sim=replace(cfg.sim, domain=domain),
        )
        self.env = collect.make_env(env_cfg, tc.n_envs)
        self.dreams = DreamEnv(self.env, cfg)
        self.norm = norm
        self.bound = PPOConfig()
        self.model_cfg = wm.ModelConfig()

        def adam(lr):
            return optax.chain(optax.clip_by_global_norm(tc.max_grad_norm), optax.adam(lr))

        def falling(lr):
            return optax.cosine_decay_schedule(lr, tc.iterations * tc.policy_updates, tc.lr_end)

        # separate clipping: the estimator's gradient must not shrink the actor's
        self.policy_opt = {
            "actor": adam(falling(tc.policy_lr)),
            "est": adam(falling(tc.est_lr)),
        }
        self.model_opt = adam(tc.model_lr)
        self.warmup_opt = adam(tc.warmup_lr)

        n, dom = tc.n_envs, cfg.sim.domain
        self.honest = jp.arange(n) < n // 2
        rough = collect.Disturbance(action_noise=tc.action_noise)
        self.noise = tc.action_noise * jp.maximum(jp.linspace(-1.0, 1.0, n), 0.0)[:, None]
        interval = jp.where(self.honest, dom.push_interval_s, rough.push_interval_s)
        self.push_prob = (self.env.dt / interval)[:, None]
        self.push_speed = jp.where(self.honest, dom.push_vel_range, rough.push_speed)[:, None]
        # spread independently of the action noise, which grows with the env's number
        spread = jp.mod(0.618 * jp.arange(n), 1.0)
        self.offset_scale = jp.where(self.honest, 1.0, 1.0 + (tc.offset_scale - 1.0) * spread)
        steps = cfg.sim.steps
        self.drawn_delays = steps(low), steps(longest)
        shortest = steps(tc.shortest_delay or low)
        if shortest < cfg.sim.n_substeps:
            raise ValueError("the shortest delay must be at least one control period")
        self.min_delay = jp.where(self.honest, steps(low), shortest)
        self.max_delay = jp.where(self.honest, steps(high), steps(longest))
        self.initial_policy = {k: params[k] for k in ("actor", "est")}
        # the ones before only fill the buffer
        self.first_iteration = tc.buffer_steps // tc.env_steps

    def worsen(self, env_state: LocoState, new: jax.Array) -> LocoState:
        """Map the calibration errors and delays that robots starting an episode (new: (n,))
        drew onto the range each robot is to have."""
        sim, domain = env_state.sim, env_state.sim.domain
        offsets = domain["joint_offset"] * jp.where(new, self.offset_scale, 1.0)[:, None]
        drawn, (low, high) = domain["action_delay"], self.drawn_delays
        share = (drawn - low) / max(high - low, 1)
        delay = jp.round(self.min_delay + share * (self.max_delay - self.min_delay))
        domain = {
            **domain,
            "joint_offset": offsets,
            "action_delay": jp.where(new, delay.astype(drawn.dtype), drawn),
        }
        now = jp.where(new, delay.astype(sim.delay.dtype), sim.delay)
        return env_state._replace(sim=sim._replace(domain=domain, delay=now))

    def simulate(self, policy: dict, env_state: LocoState, rng: jax.Array):
        """`env_steps` periods -> (env state, Steps (env_steps, n, ...), honest score)."""
        n = self.tc.n_envs

        def one(state, key):
            k_act, k_do, k_dir = jax.random.split(key, 3)
            action, _ = nets.actor_forward(policy, self.norm, state.obs["actor"])
            action += self.noise * jax.random.normal(k_act, action.shape)
            kick = jax.random.uniform(k_dir, (n, 2), minval=-1.0, maxval=1.0) * self.push_speed
            kick *= jax.random.bernoulli(k_do, self.push_prob, (n, 1))
            state, record = collect.period(self.env, state, action, kick)
            state = self.worsen(state, record.end)
            terms = {k: state.info["rewards"][k] for k in LOGGED_TERMS}
            return state, (record, state.reward, state.done, terms)

        keys = jax.random.split(rng, self.tc.env_steps)
        env_state, (data, reward, done, terms) = jax.lax.scan(one, env_state, keys)
        score = {
            "sim/reward": jp.mean(reward, where=self.honest) / self.env.dt,
            "sim/falls_per_min": jp.mean(done, where=self.honest) * 60.0 / self.env.dt,
            **{
                f"sim/{name}": jp.sqrt(jp.mean(terms[k], where=self.honest) / LOGGED_TERMS[k][1])
                for k, (name, _) in LOGGED_TERMS.items()
            },
        }
        return env_state, data, score

    def record(self, policy, env_state, data, starts, it: jax.Array, rng: jax.Array):
        """Simulate and store: `starts` gets the robots before, `data` what happened next.
        Iteration `it` owns slot it % start_snapshots of the one and the periods from
        it * env_steps (mod buffer_steps) of the other."""
        now = jax.vmap(self.dreams.start)(env_state)
        slot = it % self.tc.start_snapshots
        starts = jax.tree_util.tree_map(lambda ring, x: ring.at[slot].set(x), starts, now)
        env_state, new, score = self.simulate(policy, env_state, rng)
        at = (it * self.tc.env_steps) % self.tc.buffer_steps
        data = jax.tree_util.tree_map(
            lambda ring, x: jax.lax.dynamic_update_slice_in_dim(ring, x, at, axis=0), data, new
        )
        return env_state, data, starts, score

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

    def imagined_return(
        self, policy: dict, model: dict, dream: Dream, recorded: wm.Steps, rng: jax.Array
    ):
        """Discounted reward per second of one dream along its recording (horizon + 1, ...)
        -> (value, metrics)."""
        tc = self.tc
        fix = wm.corrections(model, recorded, self.env.ctrl.geo)
        valid = jp.append(1.0, wm.same_episode(recorded)[:-1]) > 0
        recorded = jax.tree_util.tree_map(lambda x: x[:-1], recorded)

        def one(carry, x):
            dream, alive = carry
            period, fix, valid, key = x
            k_act, k_step = jax.random.split(key)
            mean, _ = nets.actor_forward(policy, self.norm, dream.info["hist"].reshape(-1))
            action = mean + tc.dream_noise * jax.random.normal(k_act, mean.shape)
            dream, out = self.dreams.step(model, dream, action, period, fix, valid, k_step)
            over = jp.maximum(jp.abs(mean) - self.bound.bound_soft, 0.0)
            reward = alive * out.reward
            return (dream, alive * (1.0 - out.fell)), (reward, jp.sum(jp.square(over)))

        keys = jax.random.split(rng, tc.horizon)
        (_, alive), (reward, bound) = jax.lax.scan(
            one, (dream, jp.ones(())), (recorded, fix, valid, keys)
        )
        weight = tc.gamma ** jp.arange(tc.horizon)
        value = jp.sum(weight * reward) / (jp.sum(weight) * self.env.dt)
        return value, {
            "dream/reward": jp.mean(reward) / self.env.dt,
            "dream/fell": 1.0 - alive,
            "policy/bound": jp.mean(bound),
        }

    def policy_loss(self, policy: dict, model: dict, batch: Dream, recorded: wm.Steps, rng):
        n = len(batch.yaw)
        run = jax.vmap(self.imagined_return, (None, None, 0, 1, 0))
        value, metrics = run(policy, model, batch, recorded, jax.random.split(rng, n))
        metrics = jax.tree_util.tree_map(jp.mean, metrics)
        # the estimator learns from simulated states only
        _, est = nets.actor_forward(policy, self.norm, batch.info["hist"].reshape(n, -1))
        est_loss = jp.mean(jp.square(est - batch.est))
        loss = -jp.mean(value) + self.bound.bound_coef * metrics["policy/bound"] + est_loss
        return loss, {**metrics, "policy/est_loss": est_loss}

    def sample_starts(self, data: wm.Steps, starts: Dream, it: jax.Array, rng: jax.Array):
        """`dreams` random robots from recent iterations, and the horizon + 1 periods recorded
        from there -> (Dream (dreams, ...), Steps (horizon + 1, dreams, ...))."""
        tc = self.tc
        k_age, k_env = jax.random.split(rng)
        # iterations ago; the newest ones do not have a whole horizon on record yet
        first = -(-(tc.horizon + 1) // tc.env_steps) - 1
        age = jax.random.randint(k_age, (tc.dreams,), first, tc.start_snapshots)
        env = jax.random.randint(k_env, (tc.dreams,), 0, tc.n_envs)
        slot = (it - age) % tc.start_snapshots
        t = (it - age) * tc.env_steps + jp.arange(tc.horizon + 1)[:, None]
        return (
            jax.tree_util.tree_map(lambda x: x[slot, env], starts),
            jax.tree_util.tree_map(lambda x: x[t % tc.buffer_steps, env], data),
        )

    def update_policy(self, policy, opt_state, model, data, starts, it, rng):
        k_pick, k_loss = jax.random.split(rng)
        batch, recorded = self.sample_starts(data, starts, it, k_pick)
        grad, metrics = jax.grad(self.policy_loss, has_aux=True)(
            policy, model, batch, recorded, k_loss
        )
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
        env, data, starts, metrics = self.record(ts.policy, ts.env, ts.data, ts.starts, it, k_sim)
        oldest = ((it + 1) * tc.env_steps) % tc.buffer_steps
        model, model_opt, m = self.update_model(
            ts.model, ts.model_opt, data, False, oldest, jax.random.split(k_model, tc.model_updates)
        )
        metrics |= m

        def one(carry, key):
            policy, opt_state, m = self.update_policy(*carry, model, data, starts, it, key)
            return (policy, opt_state), m

        (policy, policy_opt), m = jax.lax.scan(
            one, (ts.policy, ts.policy_opt), jax.random.split(k_policy, tc.policy_updates)
        )
        metrics |= jax.tree_util.tree_map(jp.mean, m)
        return TrainState(policy, policy_opt, model, model_opt, env, data, starts, rng), metrics

    def fill(self, rng: jax.Array):
        """Robots spread over their episodes, then one buffer of the initial policy
        -> (env state, data, starts, honest score)."""
        tc, n = self.tc, self.tc.n_envs
        k_reset, k_age, k_run = jax.random.split(rng, 3)
        env = jax.jit(jax.vmap(self.env.reset))(jax.random.split(k_reset, n))
        age = jax.random.randint(k_age, (n,), 0, self.cfg.episode_steps, jp.int32)
        env = env._replace(info={**env.info, "step": age})
        env = self.worsen(env, jp.ones(n, bool))

        _, steps, _ = jax.eval_shape(self.simulate, self.initial_policy, env, k_run)
        data = jax.tree_util.tree_map(
            lambda x: jp.zeros((tc.buffer_steps, *x.shape[1:]), x.dtype), steps
        )
        starts = jax.tree_util.tree_map(
            lambda x: jp.zeros((tc.start_snapshots, *x.shape), x.dtype),
            jax.eval_shape(jax.vmap(self.dreams.start), env),
        )
        record = jax.jit(self.record, donate_argnums=(1, 2, 3))
        scores = []
        for it, key in enumerate(jax.random.split(k_run, self.first_iteration)):
            env, data, starts, score = record(
                self.initial_policy, env, data, starts, jp.asarray(it), key
            )
            scores.append(score)
        return env, data, starts, jax.tree_util.tree_map(lambda *v: sum(v) / len(v), *scores)

    def setup(self) -> TrainState:
        """Fill the buffer with the initial policy and fit the model to it."""
        tc = self.tc
        rng, k_fill, k_init, k_fit = jax.random.split(jax.random.PRNGKey(tc.seed), 4)
        env, data, starts, score = self.fill(k_fill)
        print(f"initial policy: {_line(score)}", flush=True)
        model = wm.init(k_init, self.model_cfg, data, self.env.ctrl.geo)
        opt_state = self.warmup_opt.init(model["net"])
        for keys in jp.array_split(jax.random.split(k_fit, tc.warmup_updates), 6):
            model, opt_state, m = self.update_model(
                model, opt_state, data, True, jp.zeros((), jp.int32), keys
            )
            print(f"model warm-up: {_line(m)}", flush=True)
        policy = jax.tree_util.tree_map(jp.array, self.initial_policy)
        policy_opt = {k: opt.init(policy[k]) for k, opt in self.policy_opt.items()}
        model_opt = self.model_opt.init(model["net"])
        return TrainState(policy, policy_opt, model, model_opt, env, data, starts, rng)


def _line(metrics: dict) -> str:
    return "  ".join(f"{k.split('/')[-1]} {float(v):.3g}" for k, v in metrics.items())


def _setting(text: str) -> tuple[str, str, object]:
    """'section.name=value' of LocoConfig, the value as JSON -> (section, name, value)."""
    try:
        path, value = text.split("=")
        section, name = path.split(".")
        if section == "sim":
            raise ValueError("the simulated robot is not a setting of a run")
        value = json.loads(value)
        current = getattr(LocoConfig(), section)
        old = current[name] if isinstance(current, dict) else getattr(current, name)
    except (ValueError, AttributeError, KeyError) as e:
        raise argparse.ArgumentTypeError(f"not a setting of LocoConfig: {text!r}") from e
    if isinstance(old, tuple):
        value = tuple(value)
    return section, name, value


def apply_settings(cfg: LocoConfig, settings: list[tuple[str, str, object]]) -> LocoConfig:
    for section, name, value in settings:
        current = getattr(cfg, section)
        if isinstance(current, dict):
            new = {**current, name: value}
        else:
            new = replace(current, **{name: value})
        cfg = replace(cfg, **{section: new})
    return cfg


def train(cfg: LocoConfig, tc: TrainConfig) -> None:
    if tc.buffer_steps % tc.env_steps:
        raise ValueError("buffer_steps must be a multiple of env_steps")
    if not tc.horizon < tc.start_snapshots * tc.env_steps <= tc.buffer_steps:
        raise ValueError("the snapshots must reach back over a horizon, and the buffer over them")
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
            ts, m = trainer.iteration(ts, jp.asarray(trainer.first_iteration + it))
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
    p.add_argument(
        "--set",
        type=_setting,
        action="append",
        default=[],
        help="section.name=value of LocoConfig for this run, e.g. rewards.feet_slip=-0.3,\n"
        "gait.h0=0.03 or steer.enabled=true (repeatable)",
    )
    p.add_argument("--fresh", action="store_true", help="start from untrained networks")
    p.add_argument("--force", action="store_true", help="reuse an existing run name")
    fields = {
        "seed": int,
        "iterations": int,
        "horizon": int,
        "policy_lr": float,
        "lr_end": float,
        "offset_scale": float,
        "shortest_delay": float,
        "longest_delay": float,
    }
    for field, kind in fields.items():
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
        **{field: getattr(args, field) for field in fields},
    )
    train(apply_settings(gait_from_ckpt(LocoConfig(), args.init), args.set), tc)


if __name__ == "__main__":
    main()
