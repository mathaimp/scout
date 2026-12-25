"""Simulator transitions for fitting the world model.

Runs a policy in LocoEnv and records what `model.Steps` needs. Three things differ from
training, all so that the data covers what a changing policy will visit:
  - action noise, from none to `Disturbance.action_noise`, spread over the envs
  - pushes, applied here instead of inside the simulator so that they can be recorded
  - episodes run on past the env's fall limits, so the data shows how a fall goes
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import jax
import jax.numpy as jp

from scout_rl.loco.config import LocoConfig
from scout_rl.loco.env import LocoEnv, LocoState
from scout_rl.wm import state as ws
from scout_rl.wm.model import Steps

Policy = Callable[[jax.Array], jax.Array]  # actor observations (n, H * 38) -> actions (n, 14)


@dataclass(frozen=True)
class Disturbance:
    action_noise: float = 0.6  # std of the noisiest env, in action units
    push_interval_s: float = 2.0  # mean time between pushes
    push_speed: float = 1.0  # m/s, largest kick per world axis


def make_env(
    cfg: LocoConfig, n_envs: int, max_tilt: float = 1.2, min_height: float = 0.05
) -> LocoEnv:
    """The locomotion env with looser fall limits (rad, m) and its own pushes off."""
    if cfg.sim.terrain is not None:
        raise ValueError("the world model's state assumes flat ground")
    shortest_s = min(cfg.sim.domain.action_delay_range_s[0], cfg.sim.nominal_action_delay_s)
    if cfg.sim.steps(shortest_s) < cfg.sim.n_substeps:
        raise ValueError("the transport delay must be at least one control period")
    sim = replace(cfg.sim, pushes=False)
    return LocoEnv(replace(cfg, sim=sim, max_tilt=max_tilt, min_height=min_height), n_envs)


def observe(env: LocoEnv, state: LocoState) -> dict:
    """The part of a `Steps` record known before the period starts, for one robot."""
    sim = state.sim
    info = state.info
    return {
        "order": jp.concatenate([info["cmd"], jp.stack([info["mode"], info["heading"]])]),
        "state": ws.robot_state(sim.data.qpos, sim.data.qvel),
        "applied": ws.servo_goals(
            sim.target_buf,
            sim.delay,
            env.cfg.sim.n_substeps,
            sim.domain["joint_offset"],
            env.sim.joint_lower,
            env.sim.joint_upper,
        ),
        "domain": ws.domain_vector(sim.domain),
    }


def period(
    env: LocoEnv, state: LocoState, action: jax.Array, kick: jax.Array
) -> tuple[LocoState, Steps]:
    """Kick the bases by `kick` (n, 2) (world xy, m/s), step every env, record the period."""
    record = jax.vmap(lambda s: observe(env, s))(state)
    data = state.sim.data
    kick_3d = jp.concatenate([kick, jp.zeros((len(kick), 1))], axis=1)
    record["kick"] = jax.vmap(ws.to_base)(data.qpos[:, 3:7], kick_3d)
    data = data.replace(qvel=data.qvel.at[:, :2].add(kick))
    state = jax.vmap(env.step)(state._replace(sim=state.sim._replace(data=data)), action)
    record["contact"] = jax.vmap(env.sim.privileged)(state.sim)["foot_contact"]
    # an episode that just ended reads 0 here; the model works with the logarithm
    record["joint_acc"] = jp.maximum(jp.sum(state.sim.qacc_sq, axis=-1), 1.0)
    record["end"] = state.done | state.truncation
    return state, Steps(**record)


def collect(
    env: LocoEnv,
    policy: Policy,
    groups: Sequence[tuple[int, Disturbance]],
    rng: jax.Array,
    steps: int,
) -> list[Steps]:
    """Roll `policy` out for `steps` periods -> per group of envs, Steps (steps, envs, ...).

    The group sizes add up to the env's n_envs; running them together compiles once.
    """
    sizes = [n for n, _ in groups]
    n = sum(sizes)
    noise = jp.concatenate([jp.linspace(0.0, d.action_noise, k) for k, d in groups])[:, None]
    push_prob = jp.repeat(
        jp.array([env.dt / d.push_interval_s for _, d in groups]), jp.array(sizes)
    )[:, None]
    push_speed = jp.repeat(jp.array([d.push_speed for _, d in groups]), jp.array(sizes))[:, None]

    def one(state: LocoState, key: jax.Array):
        k_act, k_do, k_dir = jax.random.split(key, 3)
        kick = push_speed * jax.random.uniform(k_dir, (n, 2), minval=-1.0, maxval=1.0)
        kick *= jax.random.bernoulli(k_do, push_prob, (n, 1))
        action = policy(state.obs["actor"])
        action += noise * jax.random.normal(k_act, action.shape)
        return period(env, state, action, kick)

    k_reset, k_time, k_run = jax.random.split(rng, 3)
    state = jax.jit(jax.vmap(env.reset))(jax.random.split(k_reset, n))
    # spread the time-outs, as in training: otherwise every episode ends on the same step
    age = jax.random.randint(k_time, (n,), 0, env.cfg.episode_steps, jp.int32)
    state = state._replace(info={**state.info, "step": age})
    run = jax.jit(lambda s, k: jax.lax.scan(one, s, jax.random.split(k, steps))[1])
    data = run(state, k_run)
    first = [sum(sizes[:i]) for i in range(len(sizes))]
    return [
        jax.tree_util.tree_map(lambda x, a=a, k=k: x[:, a : a + k], data)
        for a, k in zip(first, sizes, strict=True)
    ]
