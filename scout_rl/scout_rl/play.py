"""Interactive playback of a trained Scout policy in the MuJoCo viewer.

Physics runs on GPU via the training env (exact dynamics, PD gains, gait
clock); the CPU copy of the model only drives visualization.

Keys: W/S vx +-0.1, A/D vy +-0.1, Q/E wz +-0.1, Space = stand, R = reset.
"""

import argparse
import os
import time

import numpy as np
import warp as wp

wp.init()
import jax
import jax.numpy as jp
from flax import nnx

from scout_rl.configs.walking import baseline
from scout_rl.env import ScoutEnv
from scout_rl.train import load_meta, load_params_like, build_policy

# GLFW keycodes
KEY_W, KEY_A, KEY_S, KEY_D = 87, 65, 83, 68
KEY_Q, KEY_E, KEY_R, KEY_F = 81, 69, 82, 70
KEY_SPACE = 32

VX_LIM = (-0.5, 0.6)
VY_LIM = (-0.3, 0.3)
WZ_LIM = (-0.5, 0.5)


def load_policy(ckpt_path):
    meta = load_meta(ckpt_path)
    step, template, init_carry = build_policy(meta)
    params = load_params_like(template, ckpt_path)

    @jax.jit
    def policy(carry, obs):
        # single-env (non-vmapped) play: give the net an explicit batch
        # axis (GRUCell needs carry/obs batch agreement) and return a flat
        # (action_size,) action for env.step's delay buffer concat
        carry, mean, _, _ = step(params, carry, obs[None])
        return carry, mean[0]

    return policy, init_carry, int(meta["obs_size"])


def make_obs_adapter(env_obs_size, ckpt_obs_size):
    """Adapt env obs to a checkpoint trained on a different obs layout.

    Obs layout only ever grows by appending dims, so a legacy checkpoint
    runs correctly on the first ckpt_obs_size dims of a newer env.
    """
    if ckpt_obs_size == env_obs_size:
        return lambda obs: obs
    if ckpt_obs_size < env_obs_size:
        print(
            f"note: checkpoint obs ({ckpt_obs_size}) < env obs ({env_obs_size}); "
            f"legacy policy runs on first {ckpt_obs_size} dims",
            flush=True,
        )
        return lambda obs: obs[:ckpt_obs_size]
    raise SystemExit(
        f"checkpoint expects {ckpt_obs_size} obs dims but env provides "
        f"{env_obs_size}; this checkpoint is incompatible with the current env"
    )


def run_nogui(ckpt_path, cmd, seed, n_steps):
    policy, init_carry, ckpt_obs = load_policy(ckpt_path)
    env = ScoutEnv(cfg=baseline, n_envs=1)
    adapt_obs = make_obs_adapter(env.obs_size, ckpt_obs)
    env_step = jax.jit(env.step)
    state = env.reset(jax.random.PRNGKey(seed))
    carry = init_carry(1)

    ep_ret, ep_len = 0.0, 0
    for i in range(n_steps):
        state.info["command"] = jp.array(cmd)
        carry, action = policy(carry, adapt_obs(state.obs))
        state = env_step(state, action)
        carry = jp.where((state.done | state.info["truncation"])[None], 0.0, carry)
        ep_ret += float(state.reward)
        ep_len += 1
        if state.done or state.info["truncation"]:
            print(f"episode end: len={ep_len} return={ep_ret:.2f}")
            ep_ret, ep_len = 0.0, 0
        assert not np.isnan(np.asarray(state.obs)).any(), "obs NaN"

    # note: env resamples its internal command every cmd_resample_every
    # steps; the host override above always wins, so tracking (not this
    # snapshot) is the real check
    vel = np.asarray(state.info["linvel"])
    hgt = float(state.info["base_height"])
    print(f"nogui ok: {n_steps} steps")
    print(f"  cmd={cmd.tolist()}  base vel={vel.tolist()}  height={hgt:.3f}")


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


def play(ckpt_path, cmd0, seed):
    # force the X11/GLX backend: the wayland EGL path can't reach the
    # host driver in this env (GLFW tries wayland first otherwise)
    os.environ.pop("WAYLAND_DISPLAY", None)
    os.environ.setdefault("MUJOCO_GL", "glx")

    _preload_nix_gl()

    import mujoco
    import mujoco.viewer
    policy, init_carry, ckpt_obs = load_policy(ckpt_path)
    env = ScoutEnv(cfg=baseline, n_envs=1)
    adapt_obs = make_obs_adapter(env.obs_size, ckpt_obs)
    env_step = jax.jit(env.step)
    state = env.reset(jax.random.PRNGKey(seed))
    carry = init_carry(1)

    mj_data = mujoco.MjData(env._mj_model)
    cmd = np.array(cmd0, dtype=np.float64)
    h_lim = baseline.height_range

    def apply_key(keycode):
        nonlocal cmd
        if keycode == KEY_W:
            cmd[0] = np.clip(cmd[0] + 0.1, *VX_LIM)
        elif keycode == KEY_S:
            cmd[0] = np.clip(cmd[0] - 0.1, *VX_LIM)
        elif keycode == KEY_A:
            cmd[1] = np.clip(cmd[1] + 0.1, *VY_LIM)
        elif keycode == KEY_D:
            cmd[1] = np.clip(cmd[1] - 0.1, *VY_LIM)
        elif keycode == KEY_Q:
            cmd[2] = np.clip(cmd[2] + 0.1, *WZ_LIM)
        elif keycode == KEY_E:
            cmd[2] = np.clip(cmd[2] - 0.1, *WZ_LIM)
        elif keycode == KEY_R:
            cmd[3] = np.clip(cmd[3] + 0.01, *h_lim)
        elif keycode == KEY_F:
            cmd[3] = np.clip(cmd[3] - 0.01, *h_lim)
        elif keycode == KEY_SPACE:
            cmd[:] = 0.0
        else:
            return
        print(
            f"cmd: vx={cmd[0]:+.1f} vy={cmd[1]:+.1f} wz={cmd[2]:+.1f} "
            f"dh={cmd[3]:+.2f}",
            flush=True,
        )

    ep_ret, ep_len = 0.0, 0
    next_t = time.perf_counter()

    with mujoco.viewer.launch_passive(
        env._mj_model, mj_data, key_callback=apply_key
    ) as viewer:
        print(
            "keys: W/S vx, A/D vy, Q/E yaw, R/F height, Space stand | "
            "close window or Ctrl+C to exit",
            flush=True,
        )
        while viewer.is_running():
            state.info["command"] = jp.array(cmd)
            carry, action = policy(carry, adapt_obs(state.obs))
            state = env_step(state, action)
            carry = jp.where(
                (state.done | state.info["truncation"])[None], 0.0, carry
            )
            ep_ret += float(state.reward)
            ep_len += 1

            qpos, qvel = jax.device_get([state.data.qpos, state.data.qvel])
            mj_data.qpos[:] = qpos
            mj_data.qvel[:] = qvel
            mujoco.mj_forward(env._mj_model, mj_data)

            # command arrow: green capsule on the ground along commanded dir
            with viewer.lock():
                scn = viewer.user_scn
                speed = np.linalg.norm(cmd[:2])
                if speed > 1e-3:
                    rot = mj_data.site_xmat[env._imu_site_id].reshape(3, 3)
                    d = cmd[0] * rot[:2, 0] + cmd[1] * rot[:2, 1]
                    d = d / np.linalg.norm(d)
                    length = 0.05 + 0.2 * speed
                    x, y = mj_data.qpos[:2]
                    scn.ngeom = 1
                    mujoco.mjv_initGeom(
                        scn.geoms[0],
                        mujoco.mjtGeom.mjGEOM_CAPSULE,
                        np.zeros(3),
                        np.zeros(3),
                        np.eye(3).flatten(),
                        np.array([0.2, 0.9, 0.2, 0.9], dtype=np.float32),
                    )
                    mujoco.mjv_connector(
                        scn.geoms[0],
                        mujoco.mjtGeom.mjGEOM_CAPSULE,
                        0.008,
                        np.array([x, y, 0.02]),
                        np.array([x + d[0] * length, y + d[1] * length, 0.02]),
                    )
                else:
                    scn.ngeom = 0
            viewer.sync()

            if state.done or state.info["truncation"]:
                print(f"episode end: len={ep_len} return={ep_ret:.2f}", flush=True)
                ep_ret, ep_len = 0.0, 0

            next_t += baseline.control_dt
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.perf_counter()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--cmd", type=float, nargs=6, default=[0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--nogui", type=int, default=0, help="headless N-step check")
    p.add_argument(
        "--no-randomize", action="store_true", help="disable domain randomization"
    )
    args = p.parse_args()

    if args.no_randomize:
        baseline.randomize = False

    if args.nogui:
        run_nogui(args.ckpt, np.array(args.cmd), args.seed, args.nogui)
    else:
        play(args.ckpt, np.array(args.cmd), args.seed)


if __name__ == "__main__":
    main()
