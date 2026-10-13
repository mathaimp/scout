"""Controller-agnostic evaluation: tracking, falls, heading, smoothness.

    python -m scout_rl.loco.evaluate --ckpt checkpoints/loco_xxx/ckpt_N.npz [--out FILE]
    python -m scout_rl.loco.evaluate --open-loop          # generator alone

All metrics come from the simulated robot (never from the controller),
so any controller (policy or bare generator) is measured identically:
  track    achieved / commanded speed along the commanded axis
  fall%    episodes that terminated
  yaw°     |heading change| at the end (straight commands)
  qacc     RMS joint acceleration (rad/s^2)   -- servo-level smoothness
  rp_rate  RMS roll/pitch rate (rad/s)        -- body wobble
  vz       RMS vertical base velocity (m/s)   -- bounce
  slip     mean stance-foot speed (m/s)
and, for standing, the body height and the fraction of time each foot is in
contact (a lifted foot = the tripod stance that rejected v8-v11).
"""

import argparse
import time
from dataclasses import replace

import numpy as np
import warp as wp

wp.config.quiet = True  # no init banner or per-module "load ... took X ms" lines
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


def rollout(env, policy, cmd_at, hold, seconds=10.0, window_s=3.0, override=None, seed=0):
    """Batched closed-loop rollout on a LocoEnv; per-env metric arrays.

    policy: actor-obs -> action, or None for the bare generator (zero action)
    cmd_at(t) -> (n, 3) command at control step t (constant or scheduled)
    hold: (n,) bool — heading hold, latched on the compass at t=0
    override(state) -> state, applied after reset and every step (e.g. to
      pin per-env domain parameters for stress tests)
    Metrics are averaged over t >= window_s on envs that have not fallen.
    """
    n = len(hold)
    hold = jp.asarray(hold)
    fns = getattr(env, "_eval_fns", None)
    if fns is None:  # compile once per env, reuse across controllers
        fns = env._eval_fns = (jax.jit(jax.vmap(env.reset)), jax.jit(jax.vmap(env.step)),
                               jax.jit(jax.vmap(env.sim.privileged)))
    reset, step, priv = fns
    act = (lambda o: jp.zeros((n, env.action_size))) if policy is None else policy
    override = override or (lambda st: st)

    def pin(st, t, first):
        info = dict(st.info)
        info["cmd"] = jp.asarray(cmd_at(t), jp.float32)
        info["mode"] = jp.where(hold, 3, 0).astype(info["mode"].dtype)
        if first:  # latch on the compass reading, like pressing "go straight"
            info["heading"] = info["yaw_meas"]
        info["timer"] = jp.full_like(info["timer"], 10**6)
        return override(st._replace(info=info))

    dt = env.dt
    steps, w0 = int(round(seconds / dt)), int(round(window_s / dt))
    st = pin(reset(jax.random.split(jax.random.PRNGKey(seed), n)), 0, True)
    fallen = jp.zeros(n, bool)
    t_fall = jp.full(n, jp.nan)
    keys = ("vx", "vy", "wz", "qacc", "rp", "vz", "slip", "err_lin", "err_wz",
            "err_raw_lin", "err_raw_wz", "h", "c0", "c1", "c2", "c3", "cnt")
    acc = {k: jp.zeros(n) for k in keys}
    for t in range(steps - 1):  # stop before the episode's time-out reset
        st = pin(step(st, act(st.obs["actor"])), t + 1, False)
        new_fall = st.done & ~fallen
        t_fall = jp.where(new_fall, (t + 1) * dt, t_fall)
        fallen = fallen | st.done
        if t >= w0:
            p = priv(st.sim)
            ok = (~fallen).astype(jp.float32)
            v, w = p["base_linvel"], p["base_angvel"]
            contact = p["foot_contact"]
            slip = jp.sum(contact * jp.linalg.norm(p["foot_vel"][..., :2], axis=-1), -1) / \
                jp.maximum(jp.sum(contact, -1), 1.0)
            cmd_s = st.info["cmd_s"]  # the (ramped) command the env actually applied
            raw = st.info["cmd"]  # the stick command before ramping (responsiveness)
            for k, val in (("vx", v[:, 0]), ("vy", v[:, 1]), ("wz", w[:, 2]),
                           ("qacc", jp.mean(st.sim.qacc_sq, -1)),
                           ("rp", jp.sum(jp.square(w[:, :2]), -1)), ("vz", jp.square(v[:, 2])),
                           ("slip", slip),
                           ("err_lin", jp.sum(jp.square(v[:, :2] - cmd_s[:, :2]), -1)),
                           ("err_wz", jp.square(w[:, 2] - cmd_s[:, 2])),
                           ("err_raw_lin", jp.sum(jp.square(v[:, :2] - raw[:, :2]), -1)),
                           ("err_raw_wz", jp.square(w[:, 2] - raw[:, 2])), ("h", p["base_height"]),
                           ("c0", contact[:, 0]), ("c1", contact[:, 1]), ("c2", contact[:, 2]),
                           ("c3", contact[:, 3]), ("cnt", jp.ones(n))):
                acc[k] = acc[k] + ok * val
    out = {k: np.asarray(v) / np.maximum(np.asarray(acc["cnt"]), 1) for k, v in acc.items()}
    out["fallen"] = np.asarray(fallen)
    out["t_fall"] = np.asarray(t_fall)
    out["yaw"] = np.degrees(np.abs(np.asarray(_yaw(st.sim.data.qpos[:, 3:7]))))
    return out


def summarize(m, labels, cmds):
    """Per-label rows from rollout() output. cmds: (n, 3) nominal commands
    (constant ones give a tracking ratio; schedules use err_lin/err_wz)."""
    labels, cmds = np.asarray(labels), np.asarray(cmds)
    rows = []
    for label in dict.fromkeys(labels):  # keep first-seen order
        sel = labels == label
        alive = sel & ~m["fallen"]
        g = lambda k: m[k][alive].mean() if alive.any() else np.nan
        c = cmds[sel][0]
        const = np.all(cmds[sel] == c)
        axis = int(np.argmax(np.abs(c))) if const and np.any(c) else None
        v = [g("vx"), g("vy"), g("wz")]
        rows.append(dict(
            cmd=str(label), fall=100.0 * m["fallen"][sel].mean(),
            t_fall=np.nanmean(m["t_fall"][sel]) if m["fallen"][sel].any() else np.nan,
            track=(v[axis] / c[axis]) if axis is not None else np.nan,
            vx=v[0], vy=v[1], wz=v[2],
            yaw=m["yaw"][alive].mean() if alive.any() and const and c[2] == 0 else np.nan,
            err_lin=np.sqrt(g("err_lin")), err_wz=np.sqrt(g("err_wz")),
            err_raw_lin=np.sqrt(g("err_raw_lin")), err_raw_wz=np.sqrt(g("err_raw_wz")),
            qacc=np.sqrt(g("qacc")), rp=np.sqrt(g("rp")), vz=np.sqrt(g("vz")), slip=g("slip"),
            height=g("h"), contact=[g(f"c{i}") for i in range(4)],
        ))
    return rows


def print_rows(title, rows, h_nom=None):
    """Print the table; returns its text (for --out)."""
    lines = [f"[{title}]",
             f"  {'cmd':11s} {'fall%':>5s} {'track':>6s} {'vx':>6s} {'vy':>6s} {'wz':>6s} "
             f"{'yaw°':>6s} {'qacc':>7s} {'rp_rate':>7s} {'vz':>6s} {'slip':>6s}"]
    for r in rows:
        lines.append(f"  {r['cmd']:11s} {r['fall']:5.1f} {r['track']:6.2f} {r['vx']:+6.2f} "
                     f"{r['vy']:+6.2f} {r['wz']:+6.2f} {r['yaw']:6.1f} {r['qacc']:7.1f} "
                     f"{r['rp']:7.3f} {r['vz']:6.3f} {r['slip']:6.3f}")
    walk = [r for r in rows if r["cmd"] != "stand"]
    lines.append(f"  {'MEAN walk':11s} {np.nanmean([r['fall'] for r in walk]):5.1f} "
                 f"{np.nanmean([r['track'] for r in walk]):6.2f} {'':6s} {'':6s} {'':6s} "
                 f"{np.nanmean([r['yaw'] for r in walk]):6.1f} {np.nanmean([r['qacc'] for r in walk]):7.1f} "
                 f"{np.nanmean([r['rp'] for r in walk]):7.3f} {np.nanmean([r['vz'] for r in walk]):6.3f} "
                 f"{np.nanmean([r['slip'] for r in walk]):6.3f}")
    for r in rows:
        if r["cmd"] == "stand":
            nom = f" (nominal {h_nom * 1000:.1f})" if h_nom else ""
            lines.append(f"  stand pose: height {r['height'] * 1000:.1f} mm{nom}, feet in contact "
                         f"FL FR BL BR {' '.join(f'{c:.2f}' for c in r['contact'])}")
    text = "\n".join(lines)
    print("\n" + text, flush=True)
    return text


# ------------------------------------------------------------------ loco
def eval_loco(cfg, n_per, policy=None, title="loco"):
    """-> (rows, printed table text)."""
    from scout_rl.loco.env import LocoEnv

    labels = [c[0] for c in COMMANDS for _ in range(n_per)]
    cmds = np.array([c[1] for c in COMMANDS for _ in range(n_per)], np.float32)
    hold = np.array([c[2] for c in COMMANDS for _ in range(n_per)])
    env = LocoEnv(cfg, len(labels))
    rows = summarize(rollout(env, policy, lambda t: cmds, hold), labels, cmds)
    return rows, print_rows(title, rows, env.h_nom)


def load_loco_policy(ckpt):
    from scout_rl.loco.networks import load_actor

    return load_actor(ckpt)


def main():
    from scout_rl.loco.config import LocoConfig

    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="")
    p.add_argument("--open-loop", action="store_true")
    p.add_argument("--per-cmd", type=int, default=32)
    p.add_argument("--nominal", action="store_true", help="no randomization/pushes")
    p.add_argument("--v2-conditions", action="store_true",
                   help="evaluate under loco_v2's training randomization (the normal-controls bar)")
    p.add_argument("--out", default="", help="also write the table(s) to this file")
    args = p.parse_args()

    cfg = LocoConfig()
    if args.v2_conditions:
        from scout_rl.loco.config import v2_conditions

        cfg = v2_conditions(cfg)
    if args.nominal:
        cfg = replace(cfg, sim=replace(cfg.sim, randomize=False, pushes=False))
    tables = []
    if args.open_loop:
        tables.append(eval_loco(cfg, args.per_cmd, None, "generator only (zero action)")[1])
    if args.ckpt:
        from scout_rl.loco.config import gait_from_ckpt

        tables.append(eval_loco(gait_from_ckpt(cfg, args.ckpt), args.per_cmd, load_loco_policy(args.ckpt),
                                f"policy {args.ckpt}")[1])
    if args.out and tables:
        flags = " ".join(f"--{k.replace('_', '-')}" for k in ("v2_conditions", "nominal", "open_loop")
                         if getattr(args, k))
        with open(args.out, "w") as f:
            f.write(f"# evaluate {flags} --per-cmd {args.per_cmd} ({time.strftime('%Y-%m-%d %H:%M')})\n")
            f.write("\n\n".join(tables) + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
