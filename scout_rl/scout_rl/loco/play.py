"""Watch a Phase-2 policy (or the bare gait generator) in the MuJoCo viewer.

    python -m scout_rl.loco.play --ckpt logs/loco_v1/ckpt_N.npz
    python -m scout_rl.loco.play --open-loop          # generator, zero action
    add --nominal to disable randomization/pushes

Physics runs on the GPU env (servo delay, DR, IMU model); the CPU model
only renders. Keys: W/S vx ±0.1, A/D vy ±0.1, Q/E wz ±0.1,
H toggle heading hold (straight-line lock), Space stand.
"""

import argparse
import os
import time
from dataclasses import replace

import numpy as np
import warp as wp

wp.init()
import jax
import jax.numpy as jp

from scout_rl.loco.config import LocoConfig
from scout_rl.loco.env import LocoEnv
from scout_rl.play import _preload_nix_gl

KEY_W, KEY_A, KEY_S, KEY_D, KEY_Q, KEY_E, KEY_H, KEY_SPACE = 87, 65, 83, 68, 81, 69, 72, 32


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", default="")
    p.add_argument("--open-loop", action="store_true")
    p.add_argument("--nominal", action="store_true")
    p.add_argument("--cmd", type=float, nargs=3, default=[0.4, 0.0, 0.0])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    assert args.ckpt or args.open_loop, "give --ckpt or --open-loop"

    os.environ.pop("WAYLAND_DISPLAY", None)
    os.environ.setdefault("MUJOCO_GL", "glx")
    _preload_nix_gl()
    import mujoco
    import mujoco.viewer

    cfg = LocoConfig()
    if args.nominal:
        cfg = replace(cfg, sim=replace(cfg.sim, randomize=False, pushes=False))
    env = LocoEnv(cfg, 1)
    step = jax.jit(env.step)
    if args.open_loop:
        policy = jax.jit(lambda o: jp.zeros(env.action_size))
    else:
        from scout_rl.loco.networks import load_actor

        policy = load_actor(args.ckpt)
    st = env.reset(jax.random.PRNGKey(args.seed))

    cmd = np.array(args.cmd, dtype=np.float32)
    lim = [cfg.cmd.vx_range, cfg.cmd.vy_range, cfg.cmd.wz_range]
    hold = [False]

    def key(k):
        idx = {KEY_W: (0, 0.1), KEY_S: (0, -0.1), KEY_A: (1, 0.1), KEY_D: (1, -0.1),
               KEY_Q: (2, 0.1), KEY_E: (2, -0.1)}
        if k in idx:
            i, dv = idx[k]
            cmd[i] = np.clip(cmd[i] + dv, *lim[i])
        elif k == KEY_SPACE:
            cmd[:] = 0.0
        elif k == KEY_H:
            hold[0] = not hold[0]
        print(f"cmd vx={cmd[0]:+.1f} vy={cmd[1]:+.1f} wz={cmd[2]:+.1f} "
              f"heading-hold={'on' if hold[0] else 'off'}", flush=True)

    def pin(st, heading):
        info = dict(st.info)
        info["cmd"] = jp.array(cmd)
        info["mode"] = jp.array(3 if hold[0] else 0, info["mode"].dtype)
        info["heading"] = jp.array(heading, info["heading"].dtype)
        info["timer"] = jp.array(10**6, info["timer"].dtype)
        return st._replace(info=info)

    m = env.sim.mj_model
    d = mujoco.MjData(m)
    heading = 0.0
    next_t = time.perf_counter()
    with mujoco.viewer.launch_passive(m, d, key_callback=key) as viewer:
        print("keys: W/S vx, A/D vy, Q/E yaw, H heading hold, Space stand", flush=True)
        while viewer.is_running():
            if not hold[0]:  # heading target follows the robot until locked
                q = np.asarray(st.sim.data.qpos[3:7])
                heading = float(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]),
                                           1 - 2 * (q[2] ** 2 + q[3] ** 2)))
            st = pin(st, heading)
            st = step(st, policy(st.obs["actor"]))
            if bool(st.done):
                print("fell — episode reset", flush=True)
            d.qpos[:], d.qvel[:] = jax.device_get([st.sim.data.qpos, st.sim.data.qvel])
            mujoco.mj_forward(m, d)
            viewer.sync()
            next_t += cfg.sim.control_dt
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.perf_counter()


if __name__ == "__main__":
    main()
