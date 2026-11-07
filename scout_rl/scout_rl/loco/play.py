"""Watch a Phase-2 policy (or the bare gait generator) in the MuJoCo viewer.

    python -m scout_rl.loco.play --ckpt checkpoints/<run>/ckpt_<steps>.npz
    python -m scout_rl.loco.play --open-loop          # generator, zero action
    python -m scout_rl.loco.play                      # the default policy (constants.DEFAULT_POLICY)
    add --nominal to disable randomization/pushes, --no-pad to ignore gamepads

Physics runs on the GPU env (servo delay, DR, IMU model); the CPU model
only renders. Heading hold is on by default: it keeps the heading while
you aren't steering and re-latches when you stop turning.

Gamepad (Xbox-style; used automatically when one is connected, hot-plug ok):
    left stick     move (forward/back = vx, left/right = vy)
    right stick X  turn
    B (hold)       stand
    Start          reset the episode
    LB / RB        speed scale down / up (25% .. 100%, default 100%)

Keyboard (used when no gamepad is connected):
    W/S vx, A/D vy, Q/E wz (±0.1 per press), Space stand,
    H heading hold on/off, R reset
"""

import argparse
import os
import time
from dataclasses import replace

import numpy as np
import warp as wp

wp.config.log_level = wp.LOG_WARNING  # no init banner or per-module "load ... took X ms" lines
wp.init()
import jax
import jax.numpy as jp

from scout_rl.loco.config import LocoConfig
from scout_rl.loco.env import LocoEnv
from scout_rl.loco.joystick import SCALES, Gamepad, stick_command

KEY_W, KEY_A, KEY_S, KEY_D, KEY_Q, KEY_E = 87, 65, 83, 68, 81, 69
KEY_H, KEY_R, KEY_SPACE = 72, 82, 32


def _preload_nix_gl():
    """Defeat conda RPATH for GL sonames on nix hosts.

    Conda python extension modules carry a DT_RPATH into the pixi lib dir,
    which beats LD_LIBRARY_PATH for their dlopen calls — so glfw would get
    conda's libEGL/libGLX even with nix paths first. Preloading the nix
    glvnd libs by absolute path (RTLD_GLOBAL) makes later soname dlopens
    resolve to these already-loaded ones. No-op outside the nix env
    (SCOUT_NIX_LIBS unset, e.g. docker).
    """
    import ctypes

    libs_dir = os.environ.get("SCOUT_NIX_LIBS", "")
    if not libs_dir:
        return
    for soname in (
        "libGLdispatch.so.0",
        "libOpenGL.so.0",
        "libEGL.so.1",
        "libGLX.so.0",
        "libGL.so.1",
    ):
        for d in libs_dir.split(":"):
            path = os.path.join(d, soname)
            if os.path.exists(path):
                try:
                    ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
                break


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt", default="", help="default: constants.DEFAULT_POLICY")
    p.add_argument("--open-loop", action="store_true")
    p.add_argument("--nominal", action="store_true")
    p.add_argument("--no-pad", action="store_true", help="ignore gamepads")
    p.add_argument(
        "--cmd",
        type=float,
        nargs=3,
        default=[0.4, 0.0, 0.0],
        help="initial keyboard command (a connected gamepad overrides it)",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--act-wz-weight", type=float, default=None, help="override the checkpoint's gait value"
    )
    args = p.parse_args()
    if not args.open_loop:
        from scout_rl.constants import resolve_ckpt

        args.ckpt = resolve_ckpt(args.ckpt)
        print(f"policy {args.ckpt}", flush=True)

    os.environ.pop("WAYLAND_DISPLAY", None)
    os.environ.setdefault("MUJOCO_GL", "glx")
    _preload_nix_gl()
    import mujoco
    import mujoco.viewer

    cfg = LocoConfig()
    if args.nominal:
        cfg = replace(cfg, sim=replace(cfg.sim, randomize=False, pushes=False))
    if not args.open_loop:
        from scout_rl.loco.config import gait_from_ckpt

        cfg = gait_from_ckpt(cfg, args.ckpt, args.act_wz_weight)
    env = LocoEnv(cfg, 1)
    step = jax.jit(env.step)
    reset = jax.jit(env.reset)
    if args.open_loop:
        policy = jax.jit(lambda o: jp.zeros(env.action_size))
    else:
        from scout_rl.loco.networks import load_actor

        policy = load_actor(args.ckpt)
    st = reset(jax.random.PRNGKey(args.seed))
    episode = [args.seed]

    pad = None if args.no_pad else Gamepad()
    c = cfg.cmd
    cmd = np.array(args.cmd, dtype=np.float32)
    lim = [c.vx_range, c.vy_range, c.wz_range]
    hold = [True]
    relatch = [True]
    want_reset = [False]
    scale_i = [len(SCALES) - 1]

    def status(prefix=""):
        print(
            f"{prefix}cmd vx={cmd[0]:+.2f} vy={cmd[1]:+.2f} wz={cmd[2]:+.2f} "
            f"heading-hold={'on' if hold[0] else 'off'} speed-scale={SCALES[scale_i[0]]:.0%}",
            flush=True,
        )

    def key(k):
        idx = {
            KEY_W: (0, 0.1),
            KEY_S: (0, -0.1),
            KEY_A: (1, 0.1),
            KEY_D: (1, -0.1),
            KEY_Q: (2, 0.1),
            KEY_E: (2, -0.1),
        }
        if k in idx:
            i, dv = idx[k]
            cmd[i] = np.clip(cmd[i] + dv, *lim[i])
        elif k == KEY_SPACE:
            cmd[:] = 0.0
        elif k == KEY_H:
            hold[0] = not hold[0]
            relatch[0] = hold[0]
        elif k == KEY_R:
            want_reset[0] = True
        else:
            return
        status()

    def pin(st):
        info = dict(st.info)
        info["cmd"] = jp.array(cmd)
        info["mode"] = jp.array(3 if hold[0] else 0, info["mode"].dtype)
        if relatch[0]:  # (re)latch on the current compass reading
            info["heading"] = info["yaw_meas"]
            relatch[0] = False
        info["timer"] = jp.array(10**6, info["timer"].dtype)
        return st._replace(info=info)

    m = env.sim.mj_model
    d = mujoco.MjData(m)
    next_t = time.perf_counter()
    with mujoco.viewer.launch_passive(m, d, key_callback=key) as viewer:
        print(
            "gamepad: left stick move, right stick X turn, B stand, Start reset, "
            "LB/RB speed | keyboard: W/S/A/D/Q/E, Space, H, R",
            flush=True,
        )
        while viewer.is_running():
            joy = pad.poll() if pad is not None else None
            if joy is not None:  # a connected gamepad owns the command
                if joy.scale_step:
                    scale_i[0] = int(np.clip(scale_i[0] + joy.scale_step, 0, len(SCALES) - 1))
                    status("speed scale -> ")
                cmd[:] = (
                    0.0
                    if joy.stand
                    else stick_command(joy.lx, joy.ly, joy.rx, SCALES[scale_i[0]], *lim)
                )
                want_reset[0] = want_reset[0] or joy.reset

            if want_reset[0]:
                episode[0] += 1
                st = reset(jax.random.PRNGKey(episode[0]))
                relatch[0] = hold[0]
                want_reset[0] = False
                print("reset", flush=True)

            st = pin(st)
            st = step(st, policy(st.obs["actor"]))
            if bool(st.done):
                print("fell — episode reset", flush=True)
                relatch[0] = hold[0]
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
