"""Straight-line deviation benchmark: open-loop vs trained policies.

Pins a forward command, rolls full episodes with the deterministic
policy mean (or zero modulation for the open-loop baseline), reports
heading/lateral deviation statistics.
"""

import argparse

import jax
import jax.numpy as jp
import numpy as np
import warp as wp

wp.init()

from scout_rl import gait as gait_fn
from scout_rl.configs.walking import baseline
from scout_rl.env import ScoutEnv


def q2y(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return jp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def load_policy(ckpt_path, seed=0):
    from scout_rl.train import build_policy, load_meta, load_params_like

    meta = load_meta(ckpt_path)
    step, template, init_carry = build_policy(meta, seed=seed)
    params = load_params_like(template, ckpt_path)

    def policy(carry, obs):
        carry, mean, _, _ = step(params, carry, obs)
        return carry, mean

    return policy, init_carry


def run(label, ckpt, n_envs=64, steps=1000, randomize=False, cmd=(0.5, 0, 0, 0, 0, 0)):
    from dataclasses import replace

    cfg = replace(baseline, randomize=randomize)
    env = ScoutEnv(cfg=cfg, n_envs=n_envs)
    policy, init_carry = (load_policy(ckpt) if ckpt else (None, None))
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step))

    st = reset(jax.random.split(jax.random.PRNGKey(0), n_envs))
    c = jp.broadcast_to(jp.asarray(cmd), (n_envs, 6))
    st.info["command"] = c
    carry = init_carry(n_envs) if ckpt else None
    yaws, fallen = [], jp.zeros((n_envs,), dtype=bool)
    # one step short of the episode boundary so end-state metrics are
    # measured BEFORE the auto-reset swaps in a fresh episode
    for t in range(steps - 1):
        if policy is None:
            a = jp.zeros((n_envs, env.action_size))
        else:
            carry, a = policy(carry, st.obs)
        st = step(st, a)
        st.info["command"] = c
        if ckpt:
            ends = st.done | st.info["truncation"]
            carry = jp.where(ends[:, None] if carry.ndim > 1 else ends, 0.0, carry)
        fallen = fallen | st.done
        yaws.append(q2y(st.data.qpos[:, 3:7]))

    yaw_t = jp.stack(yaws)  # (T, N)
    d = lambda a: np.asarray(jax.device_get(a))
    yaw_t = d(yaw_t)
    y_end = d(st.data.qpos[:, 1] - 0.0)
    x_end = d(st.data.qpos[:, 0])
    ff = d(fallen).mean()
    rms = np.sqrt((yaw_t**2).mean(axis=0)).mean()  # time-RMS yaw, env-mean
    print(
        f"{label:22s} |yaw_end|={np.abs(yaw_t[-1]).mean():.3f}  "
        f"yawRMS={rms:.3f}  max|yaw|={np.abs(yaw_t).max(axis=0).mean():.3f}  "
        f"|y_end|={np.abs(y_end).mean():.3f}  x_end={x_end.mean():+.2f}  fallen={ff:.2f}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--randomize", action="store_true")
    args = p.parse_args()

    tag = "randomized" if args.randomize else "nominal"
    print(f"=== straightness benchmark ({tag}, cmd 0.5 fwd, 10 s episodes) ===")
    run("open-loop (no policy)", None, randomize=args.randomize)
    run("dr_v6", "logs/ppo_bezier_dr_v6/ckpt_49971200.npz", randomize=args.randomize)
    run("dr_v7", "logs/ppo_bezier_dr_v7/ckpt_49971200.npz", randomize=args.randomize)


if __name__ == "__main__":
    main()
