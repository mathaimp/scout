"""Run the legacy Bezier controller (gait + IK + trained policies) on the
Phase-1 simulator layer, and ablate the new sim one feature at a time.

    python -m scout_rl.legacy_on_sim [--per-cmd 48] [--ckpt PATH]

Scenarios (each adds one Phase-1 element):
    A_nom   legacy env, randomization off              (reference)
    A_dr    legacy env, legacy randomization           (what v1-v9 trained on)
    B       new sim, legacy-equivalent: no delay, no deadband, legacy IMU
            obs, upstream hip COM                       (adapter parity vs A_nom)
    C       B + hip COM fix
    D       C + 76 ms transport delay (Mini Pupper 2)
    E       D + servo deadband + BNO055 IMU model (nominal values)
    F       full Phase-1 randomization
    G       F + pushes
"""

import argparse
from dataclasses import replace

import numpy as np
import warp as wp

wp.init()
import jax
import jax.numpy as jp
from mujoco import mjx
import mujoco.mjx.warp as mjxw

from scout_rl import constants as C
from scout_rl.configs.walking import baseline
from scout_rl.env import ScoutEnv
from scout_rl.sim.config import ServoConfig, SimConfig
from scout_rl.sim.core import Sim, SimState

UPSTREAM_HIP_IPOS = {  # upstream ROS URDF hip inertial origins
    "front_left_hip": (0.0, 0.075, 0.0),
    "front_right_hip": (0.0, -0.075, 0.0),
    "back_left_hip": (0.0, 0.075, 0.0),
    "back_right_hip": (0.0, -0.075, 0.0),
}


class LegacyOnSimEnv(ScoutEnv):
    """ScoutEnv whose physics (and optionally IMU obs) come from scout_rl.sim."""

    def __init__(self, cfg, sim_cfg: SimConfig, n_envs: int,
                 imu_model: bool = True, upstream_hip: bool = False):
        super().__init__(cfg, n_envs)
        self.sim = Sim(sim_cfg, n_envs)
        if upstream_hip:
            m = self.sim.mj_model
            for name, ipos in UPSTREAM_HIP_IPOS.items():
                m.body_ipos[m.body(name).id] = ipos
            self.sim.mjx_model = mjx.put_model(
                m, impl="warp", graph_mode=mjxw.types.GraphMode.WARP_STAGED
            )
        self._imu_model = imu_model

    @staticmethod
    def _pack(ss: SimState) -> dict:
        return {k: getattr(ss, k) for k in SimState._fields if k != "data"}

    @staticmethod
    def _unpack(state) -> SimState:
        return SimState(data=state.data, **state.info["sim"])

    def _fix_obs(self, obs, ss: SimState, rng):
        if not self._imu_model:
            return obs  # legacy: true gyro/gravity + legacy noise
        gyro, grav = self.sim.measure_imu(ss, rng)
        return obs.at[0:3].set(gyro).at[3:6].set(grav)

    def reset(self, rng):
        st = super().reset(rng)
        ss = self.sim.reset(
            jax.random.fold_in(rng, 1),
            joint_pos=st.data.qpos[C.QPOS_JOINT_START:],
            base_height=st.data.qpos[2],
        )
        info = dict(st.info)
        info["sim"] = self._pack(ss)
        obs = self._fix_obs(st.obs, ss, jax.random.fold_in(rng, 2))
        info["final_observation"] = obs
        return st._replace(data=ss.data, obs=obs, info=info)

    def _advance_physics(self, state, motor_targets):
        ss = self.sim.step(
            self._unpack(state), motor_targets, jax.random.fold_in(state.info["rng"], 3)
        )
        return ss.data, {"sim": self._pack(ss)}

    def step(self, state, action):
        st = super().step(state, action)
        obs = self._fix_obs(st.obs, self._unpack(st), jax.random.fold_in(st.info["rng"], 5))
        return st._replace(obs=obs)


# ---------------------------------------------------------------- scenarios
def legacy_equiv_sim() -> SimConfig:
    return SimConfig(
        control_dt=baseline.control_dt,  # legacy runs at 100 Hz
        randomize=False,
        pushes=False,
        nominal_action_delay_s=0.0,
        servo=ServoConfig(deadband=0.0),
    )


def make_env(name: str, n: int):
    nominal = replace(baseline, randomize=False)
    if name == "A_nom":
        return ScoutEnv(nominal, n)
    if name == "A_dr":
        return ScoutEnv(baseline, n)
    s = legacy_equiv_sim()
    if name == "B":
        return LegacyOnSimEnv(nominal, s, n, imu_model=False, upstream_hip=True)
    if name == "C":
        return LegacyOnSimEnv(nominal, s, n, imu_model=False)
    s = replace(s, nominal_action_delay_s=0.076)
    if name == "D":
        return LegacyOnSimEnv(nominal, s, n, imu_model=False)
    s = replace(s, servo=ServoConfig())
    if name == "E":
        return LegacyOnSimEnv(nominal, s, n, imu_model=True)
    s = replace(s, randomize=True)
    if name == "F":
        return LegacyOnSimEnv(nominal, s, n, imu_model=True)
    if name == "G":
        return LegacyOnSimEnv(nominal, replace(s, pushes=True), n, imu_model=True)
    raise ValueError(name)


SCENARIOS = ["A_nom", "A_dr", "B", "C", "D", "E", "F", "G"]

# (label, [vx, vy, wz, dh, roll, pitch], tracked axis index in [vx, vy, wz])
COMMANDS = [
    ("stand", [0.0, 0.0, 0.0, 0, 0, 0], None),
    ("fwd .3", [0.3, 0.0, 0.0, 0, 0, 0], 0),
    ("fwd .5", [0.5, 0.0, 0.0, 0, 0, 0], 0),
    ("fwd .6", [0.6, 0.0, 0.0, 0, 0, 0], 0),
    ("back .3", [-0.3, 0.0, 0.0, 0, 0, 0], 0),
    ("left .25", [0.0, 0.25, 0.0, 0, 0, 0], 1),
    ("yaw .4", [0.0, 0.0, 0.4, 0, 0, 0], 2),
]


def load_policy(path):
    from scout_rl.train import build_policy, load_meta, load_params_like

    meta = load_meta(path)
    step, template, init_carry = build_policy(meta)
    params = load_params_like(template, path)
    return jax.jit(lambda h, o: step(params, h, o)[:2]), init_carry


def rollout(env, policy, per_cmd, steps=999, window_start=300, seed=0):
    k = len(COMMANDS)
    n = k * per_cmd
    cmd = jp.repeat(jp.array([c[1] for c in COMMANDS], jp.float32), per_cmd, axis=0)
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step))
    st = reset(jax.random.split(jax.random.PRNGKey(seed), n))
    st.info["command"] = cmd
    h = None
    if policy is not None:
        fwd, init_carry = policy
        h = init_carry(n)

    fallen = jp.zeros(n, bool)
    vel_sum = jp.zeros((n, 3))  # body vx, vy, wz over the steady window
    for t in range(steps):
        if policy is None:
            a = jp.zeros((n, env.action_size))
        else:
            h, a = fwd(h, st.obs)
        st = step(st, a)
        st.info["command"] = cmd
        fallen = fallen | st.done
        if t >= window_start:
            wz = st.data.sensordata[:, env._gyro_idx[2]]
            v = jp.concatenate([st.info["linvel"][:, :2], wz[:, None]], axis=1)
            vel_sum = vel_sum + jp.where(fallen[:, None], 0.0, v)

    q = st.data.qpos
    yaw = jp.arctan2(2 * (q[:, 3] * q[:, 6] + q[:, 4] * q[:, 5]),
                     1 - 2 * (q[:, 5] ** 2 + q[:, 6] ** 2))
    fallen, vel_sum, yaw, y_end = map(np.asarray, jax.device_get((fallen, vel_sum, yaw, q[:, 1])))
    vel = vel_sum / (steps - window_start)

    rows = []
    for i, (label, c, axis) in enumerate(COMMANDS):
        sl = slice(i * per_cmd, (i + 1) * per_cmd)
        alive = ~fallen[sl]
        fall = 1.0 - alive.mean()
        if alive.any():
            v = vel[sl][alive].mean(axis=0)
            yaw_abs = np.degrees(np.abs(yaw[sl][alive])).mean()
            y_abs = np.abs(y_end[sl][alive]).mean()
        else:
            v, yaw_abs, y_abs = np.full(3, np.nan), np.nan, np.nan
        cv = np.array(c[:3])
        track = v[axis] / cv[axis] if axis is not None else np.nan
        rows.append(dict(cmd=label, fall=fall, vx=v[0], vy=v[1], wz=v[2],
                         track=track, yaw=yaw_abs, y=y_abs))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-cmd", type=int, default=48)
    p.add_argument("--ckpt", default="logs/ppo_bezier_dr_v9/ckpt_99942400.npz")
    p.add_argument("--scenarios", default=",".join(SCENARIOS))
    args = p.parse_args()

    names = args.scenarios.split(",")
    if len(names) > 1:
        # one process per scenario: warp buffers from earlier envs are not
        # freed in-process, and stacking 8 scenarios overflows a 4 GB GPU
        import subprocess
        import sys

        for name in names:
            subprocess.run(
                [sys.executable, "-m", "scout_rl.legacy_on_sim", "--per-cmd",
                 str(args.per_cmd), "--ckpt", args.ckpt, "--scenarios", name],
                check=True,
            )
        return

    controllers = [("open-loop", None), ("policy v9", load_policy(args.ckpt))]
    n = len(COMMANDS) * args.per_cmd
    print(f"{n} envs/scenario ({args.per_cmd} per command), 10 s episodes, "
          f"metrics over t=3-10 s on never-fallen envs; track = achieved/commanded")
    for name in names:
        env = make_env(name, n)
        for cname, pol in controllers:
            rows = rollout(env, pol, args.per_cmd)
            print(f"\n[{name}] {cname}")
            print(f"  {'cmd':9s} {'fall%':>6s} {'track':>6s} {'vx':>6s} {'vy':>6s} "
                  f"{'wz':>6s} {'|yaw|°':>7s} {'|y|cm':>6s}")
            for r in rows:
                print(f"  {r['cmd']:9s} {100*r['fall']:6.1f} {r['track']:6.2f} "
                      f"{r['vx']:+6.2f} {r['vy']:+6.2f} {r['wz']:+6.2f} "
                      f"{r['yaw']:7.1f} {100*r['y']:6.1f}", flush=True)


if __name__ == "__main__":
    main()
