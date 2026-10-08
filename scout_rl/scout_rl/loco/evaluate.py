"""Controller-agnostic evaluation: tracking, falls, heading, smoothness.

    python -m scout_rl.loco.evaluate --ckpt logs/loco_xxx/ckpt_N.npz
    python -m scout_rl.loco.evaluate --open-loop          # generator alone
    python -m scout_rl.loco.evaluate --legacy             # v9 on the same sim

All metrics come from the simulated robot (never from the controller),
so the legacy Bezier policy and the new method are measured identically:
  track    achieved / commanded speed along the commanded axis
  fall%    episodes that terminated
  yaw°     |heading change| at the end (straight commands)
  qacc     RMS joint acceleration (rad/s^2)   -- servo-level smoothness
  rp_rate  RMS roll/pitch rate (rad/s)        -- body wobble
  vz       RMS vertical base velocity (m/s)   -- bounce
  slip     mean stance-foot speed (m/s)
"""

import argparse
from dataclasses import replace

import numpy as np
import warp as wp

wp.init()
import jax
import jax.numpy as jp

# (label, [vx, vy, wz], heading-hold?) — hold latches on the measured
# (compass) yaw at the episode start; the env's hold logic runs after that
COMMANDS = [
    ("stand", [0.0, 0.0, 0.0], False),
    ("fwd .3", [0.3, 0.0, 0.0], False),
    ("fwd .3 hdg", [0.3, 0.0, 0.0], True),
    ("fwd .5", [0.5, 0.0, 0.0], False),
    ("fwd .5 hdg", [0.5, 0.0, 0.0], True),
    ("fwd .6", [0.6, 0.0, 0.0], False),
    ("back .3", [-0.3, 0.0, 0.0], False),
    ("back .3 hdg", [-0.3, 0.0, 0.0], True),
    ("left .25", [0.0, 0.25, 0.0], False),
    ("left .25 hdg", [0.0, 0.25, 0.0], True),
    ("yaw .5", [0.0, 0.0, 0.5], False),
]


def _yaw(q):
    return jp.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
                      1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))


def run(n_per, dt, reset, step, act, pin_cmd, sim_of, privileged, seconds=10.0, window_s=3.0):
    """Generic rollout. pin_cmd(state, cmd(n,3), hdg(n,), first) -> state."""
    k = len(COMMANDS)
    n = k * n_per
    cmd = jp.repeat(jp.array([c[1] for c in COMMANDS], jp.float32), n_per, axis=0)
    hdg = jp.repeat(jp.array([c[2] for c in COMMANDS]), n_per)
    st = pin_cmd(reset(jax.random.split(jax.random.PRNGKey(0), n)), cmd, hdg, True)
    steps, w0 = int(seconds / dt), int(window_s / dt)

    fallen = jp.zeros(n, bool)
    acc = {k_: jp.zeros(n) for k_ in ("vx", "vy", "wz", "qacc", "rp", "vz", "slip", "cnt")}
    ctx = None
    for t in range(steps - 1):  # stop before the 10 s auto-reset
        a, ctx = act(st, ctx)
        st = pin_cmd(step(st, a), cmd, hdg, False)
        fallen = fallen | st.done
        if t >= w0:
            s = sim_of(st)
            p = privileged(s)
            ok = (~fallen).astype(jp.float32)
            contact = p["foot_contact"]
            slip = jp.sum(contact * jp.linalg.norm(p["foot_vel"][..., :2], axis=-1), -1) / \
                jp.maximum(jp.sum(contact, -1), 1.0)
            for key, val in (("vx", p["base_linvel"][:, 0]), ("vy", p["base_linvel"][:, 1]),
                             ("wz", p["base_angvel"][:, 2]), ("qacc", jp.mean(s.qacc_sq, -1)),
                             ("rp", jp.sum(jp.square(p["base_angvel"][:, :2]), -1)),
                             ("vz", jp.square(p["base_linvel"][:, 2])), ("slip", slip),
                             ("cnt", jp.ones(n))):
                acc[key] = acc[key] + ok * val
    s = sim_of(st)
    yaw = np.degrees(np.abs(np.asarray(_yaw(s.data.qpos[:, 3:7]))))
    fallen = np.asarray(fallen)
    acc = {k_: np.asarray(v) / np.maximum(np.asarray(acc["cnt"]), 1) for k_, v in acc.items()}

    rows = []
    for i, (label, c, _) in enumerate(COMMANDS):
        sl = slice(i * n_per, (i + 1) * n_per)
        alive = ~fallen[sl]
        g = lambda key: acc[key][sl][alive].mean() if alive.any() else np.nan
        axis = int(np.argmax(np.abs(c))) if any(c) else None
        v = [g("vx"), g("vy"), g("wz")]
        rows.append(dict(
            cmd=label, fall=100 * (1 - alive.mean()),
            track=(v[axis] / c[axis]) if axis is not None else np.nan,
            vx=v[0], vy=v[1], wz=v[2],
            yaw=yaw[sl][alive].mean() if alive.any() and c[2] == 0 else np.nan,
            qacc=np.sqrt(g("qacc")), rp=np.sqrt(g("rp")), vz=np.sqrt(g("vz")), slip=g("slip"),
        ))
    return rows


def print_rows(title, rows):
    print(f"\n[{title}]")
    print(f"  {'cmd':11s} {'fall%':>5s} {'track':>6s} {'vx':>6s} {'vy':>6s} {'wz':>6s} "
          f"{'yaw°':>6s} {'qacc':>7s} {'rp_rate':>7s} {'vz':>6s} {'slip':>6s}")
    for r in rows:
        print(f"  {r['cmd']:11s} {r['fall']:5.1f} {r['track']:6.2f} {r['vx']:+6.2f} "
              f"{r['vy']:+6.2f} {r['wz']:+6.2f} {r['yaw']:6.1f} {r['qacc']:7.1f} "
              f"{r['rp']:7.3f} {r['vz']:6.3f} {r['slip']:6.3f}", flush=True)
    walk = [r for r in rows if r["cmd"] != "stand"]
    print(f"  {'MEAN walk':11s} {np.nanmean([r['fall'] for r in walk]):5.1f} "
          f"{np.nanmean([r['track'] for r in walk]):6.2f} {'':6s} {'':6s} {'':6s} "
          f"{np.nanmean([r['yaw'] for r in walk]):6.1f} {np.nanmean([r['qacc'] for r in walk]):7.1f} "
          f"{np.nanmean([r['rp'] for r in walk]):7.3f} {np.nanmean([r['vz'] for r in walk]):6.3f} "
          f"{np.nanmean([r['slip'] for r in walk]):6.3f}")


# ------------------------------------------------------------------ loco
def eval_loco(cfg, n_per, policy=None, title="loco"):
    from scout_rl.loco.env import LocoEnv

    env = LocoEnv(cfg, len(COMMANDS) * n_per)
    reset, step = jax.jit(jax.vmap(env.reset)), jax.jit(jax.vmap(env.step))
    priv = jax.jit(jax.vmap(env.sim.privileged))

    def pin(st, cmd, hdg, first):
        info = dict(st.info)
        info["cmd"] = cmd
        info["mode"] = jp.where(hdg, 3, 0).astype(info["mode"].dtype)
        if first:  # latch on the compass reading, like pressing "go straight"
            info["heading"] = info["yaw_meas"]
        info["timer"] = jp.full_like(info["timer"], 10**6)
        return st._replace(info=info)

    if policy is None:
        act = lambda st, ctx: (jp.zeros((st.reward.shape[0], env.action_size)), ctx)
    else:
        act = lambda st, ctx: (policy(st.obs["actor"]), ctx)
    rows = run(n_per, cfg.sim.control_dt, reset, step, act, pin, lambda st: st.sim, priv)
    print_rows(title, rows)
    return rows


# ------------------------------------------------------------------ legacy
def eval_legacy(n_per, ckpt):
    from scout_rl.configs.walking import baseline
    from scout_rl.legacy_on_sim import LegacyOnSimEnv, load_policy
    from scout_rl.sim.config import SimConfig

    sim_cfg = SimConfig(control_dt=baseline.control_dt)  # full Phase-1 DR, 76 ms
    env = LegacyOnSimEnv(replace(baseline, randomize=False), sim_cfg,
                         len(COMMANDS) * n_per, imu_model=True)
    reset, step = jax.jit(jax.vmap(env.reset)), jax.jit(jax.vmap(env.step))
    priv = jax.jit(jax.vmap(env.sim.privileged))
    fwd, init_carry = load_policy(ckpt)

    def pin(st, cmd, hdg, first):
        # legacy has its own heading hold built in; commands are 6-dim
        st.info["command"] = jp.concatenate([cmd, jp.zeros((cmd.shape[0], 3))], axis=1)
        return st

    def act(st, ctx):
        h = init_carry(st.obs.shape[0]) if ctx is None else ctx
        h, a = fwd(h, st.obs)
        return a, h

    rows = run(n_per, baseline.control_dt, reset, step, act, pin,
               lambda st: env._unpack(st), priv)
    print_rows(f"legacy v9 on Phase-1 sim ({ckpt})", rows)
    return rows


def load_loco_policy(ckpt):
    from scout_rl.loco.networks import load_actor

    return load_actor(ckpt)


def main():
    from scout_rl.loco.config import LocoConfig

    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="")
    p.add_argument("--open-loop", action="store_true")
    p.add_argument("--legacy", action="store_true")
    p.add_argument("--legacy-ckpt", default="logs/ppo_bezier_dr_v9/ckpt_99942400.npz")
    p.add_argument("--per-cmd", type=int, default=32)
    p.add_argument("--nominal", action="store_true", help="no randomization/pushes")
    args = p.parse_args()

    cfg = LocoConfig()
    if args.nominal:
        cfg = replace(cfg, sim=replace(cfg.sim, randomize=False, pushes=False))
    if args.legacy:
        eval_legacy(args.per_cmd, args.legacy_ckpt)
    if args.open_loop:
        eval_loco(cfg, args.per_cmd, None, "generator only (zero action)")
    if args.ckpt:
        eval_loco(cfg, args.per_cmd, load_loco_policy(args.ckpt), f"policy {args.ckpt}")


if __name__ == "__main__":
    main()
