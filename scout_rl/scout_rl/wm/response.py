"""Does the world model get the effect of changing an action right?

A trot repeats itself, so a model can predict it well and still be useless for improving a
policy: that needs the change in outcome when the actions change. This measures it against
the simulator. Three copies of each robot walk identically; then, for HORIZON periods, all
receive the actions the policy picks for the first copy, and the third also a constant
random offset. The second copy shows how much the simulator differs from itself.

For each outcome (a mean over the horizon) `compare` gives, across robots:
  corr   correlation of the imagined with the simulated change
  slope  imagined change per simulated change (1 = right size)
  floor  RMS difference between the two identical copies / RMS simulated change
"""

import jax
import jax.numpy as jp

from scout_rl.loco import kinematics as kin
from scout_rl.loco.env import LocoEnv
from scout_rl.wm import collect
from scout_rl.wm import model as wm
from scout_rl.wm import state as ws

COPIES = 3  # as is, as is again, offset
WARMUP = 100  # periods of identical walking, enough to get up to speed


def paired_runs(
    env: LocoEnv, policy: collect.Policy, robots: int, horizon: int, offset_std: float, rng
) -> wm.Steps:
    """-> Steps (horizon + 1, COPIES, robots, ...); env needs COPIES * robots envs."""
    k_reset, k_offset = jax.random.split(rng)
    offset = offset_std * jax.random.normal(k_offset, (robots, env.action_size))
    offsets = jp.stack([jp.zeros_like(offset), jp.zeros_like(offset), offset])
    no_kick = jp.zeros((COPIES * robots, 2))

    def one(state, offset_on):
        action = policy(state.obs["actor"][:robots])  # the first copy decides for all
        action = (action + offset_on * offsets).reshape(COPIES * robots, -1)
        return collect.period(env, state, action, no_kick)

    @jax.jit
    def run(state):
        offset_on = jp.arange(WARMUP + horizon + 1) >= WARMUP
        return jax.lax.scan(one, state, offset_on.astype(jp.float32))[1]

    keys = jp.tile(jax.random.split(k_reset, robots), (COPIES, 1))
    steps = run(jax.jit(jax.vmap(env.reset))(keys))
    return jax.tree_util.tree_map(
        lambda x: x[WARMUP:].reshape(horizon + 1, COPIES, robots, *x.shape[2:]), steps
    )


def outcomes(states: jax.Array) -> dict:
    """What a locomotion reward looks at, averaged over (time, robots, STATE_SIZE)."""
    values = {
        "forward speed": states[..., ws.LINVEL][..., 0],
        "sideways speed": states[..., ws.LINVEL][..., 1],
        "yaw rate": states[..., ws.ANGVEL][..., 2],
        "height": states[..., ws.HEIGHT][..., 0],
        "roll-pitch rate^2": jp.sum(jp.square(states[..., ws.ANGVEL][..., :2]), axis=-1),
    }
    return {k: jp.mean(v, axis=0) for k, v in values.items()}


def compare(params: dict, cfg: wm.ModelConfig, runs: wm.Steps, geo: kin.LegGeometry) -> dict:
    """Outcome -> {corr, slope, floor} over the robots that stayed in their episode."""
    ok = ~jp.any(runs.end[:-1], axis=(0, 1))

    def change(copy: int, imagined: bool) -> dict:
        def result(c):
            run = jax.tree_util.tree_map(lambda x: x[:, c], runs)
            if not imagined:
                return outcomes(run.state[1:])
            inputs = jax.tree_util.tree_map(lambda x: x[:-1], run)
            return outcomes(wm.imagine_batch(params, cfg, runs.state[0, 0], inputs, geo)[0])

        a, b = result(0), result(copy)
        return {k: (b[k] - a[k])[ok] for k in a}

    real, again, dream = change(2, False), change(1, False), change(2, True)
    return {
        k: {
            "corr": float(jp.corrcoef(real[k], dream[k])[0, 1]),
            "slope": float(jp.sum(real[k] * dream[k]) / jp.sum(jp.square(real[k]))),
            "floor": float(jp.sqrt(jp.mean(jp.square(again[k])) / jp.mean(jp.square(real[k])))),
        }
        for k in real
    }
