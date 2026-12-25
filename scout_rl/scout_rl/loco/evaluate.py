"""Controller-agnostic evaluation: tracking, falls, heading, smoothness.

    python -m scout_rl.loco.evaluate --ckpt checkpoints/<run>/ckpt_<steps>.npz [--out FILE]
    python -m scout_rl.loco.evaluate --open-loop          # generator alone
    python -m scout_rl.loco.evaluate --ckpt ... --terrain # per level, held-out rough map
    python -m scout_rl.loco.evaluate --ckpt ... --turn    # yaw-rate tracking, slow turns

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
contact (a lifted foot = a three-legged "tripod" stance).

--turn measures yaw-rate tracking (achieved / commanded wz), mostly turning in
place at small rates, in a separate table so the walking means stay comparable.

--terrain spawns the robots on each difficulty level of a held-out terrain
map (seed EVAL_TERRAIN_SEED, never used for training), facing along their row
towards the map centre so a walk stays on its level, and adds
  prog     distance covered along the commanded direction / commanded
           distance (a fall stops the count where it happened)
  sat%     share of joint samples at the servo's stall torque
  edge%    episodes that reached the map edge (stopped there, not a fall)
"""

import argparse
import time
from dataclasses import replace

import numpy as np
import warp as wp

wp.config.log_level = wp.LOG_WARNING  # no init banner or per-module "load ... took X ms" lines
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
TERRAIN_COMMANDS = [COMMANDS[0], COMMANDS[2], COMMANDS[-1]]  # stand, fwd .3 hdg, yaw .5
TURN_COMMANDS = [
    ("yaw .05", [0.0, 0.0, 0.05], False),
    ("yaw .1", [0.0, 0.0, 0.1], False),
    ("yaw -.1", [0.0, 0.0, -0.1], False),
    ("yaw .15", [0.0, 0.0, 0.15], False),
    ("yaw .2", [0.0, 0.0, 0.2], False),
    ("yaw .3", [0.0, 0.0, 0.3], False),
    ("yaw .5", [0.0, 0.0, 0.5], False),
    ("fwd .3 yaw .1", [0.3, 0.0, 0.1], False),
    ("fwd .3 yaw .4", [0.3, 0.0, 0.4], False),
]
EVAL_TERRAIN_SEED = 1000  # training maps use the training seed (0, 1, ...)


def _yaw(q):
    return jp.arctan2(
        2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2)
    )


def config_for(ckpt, cfg, act_wz_weight=None):
    """`cfg` with the checkpoint's own gait and controller. The simulated robot, the range
    of commands and what counts as a fall belong to the evaluation, not to the policy."""
    from scout_rl.loco.config import gait_from_ckpt

    out = gait_from_ckpt(cfg, ckpt, act_wz_weight)
    fixed = [(cfg, out, k) for k in ("sim", "episode_s", "max_tilt", "min_height")]
    fixed += [(cfg.cmd, out.cmd, k) for k in ("vx_range", "vy_range", "wz_range")]
    for before, after, key in fixed:
        assert getattr(before, key) == getattr(after, key), f"{ckpt} changes {key}"
    return out


def rollout(
    env, policy, cmd_at, hold, seconds=10.0, window_s=3.0, override=None, seed=0, level=None
):
    """Batched closed-loop rollout on a LocoEnv; per-env metric arrays.

    policy: actor-obs -> action, or None for the bare generator (zero action). A
      policy that carries state has `init_carry(n)` and is called as
      policy(obs, carry, ended) -> (action, carry), `ended` marking the envs whose
      episode was just reset
    cmd_at(t) -> (n, 3) command at control step t (constant or scheduled)
    hold: (n,) bool — heading hold, latched on the compass at t=0
    override(state) -> state, applied after reset and every step (e.g. to
      pin per-env domain parameters for stress tests)
    level: (n,) terrain level per env (terrain env only): spawn on that row,
      moving commands facing along it towards the map centre
    Metrics are averaged over t >= window_s on envs that have not fallen
    (or stopped at the map edge). yaw_err is the final heading against the integral of
    the raw command, from the start of the episode.
    """
    n = len(hold)
    hold = jp.asarray(hold)
    fns = getattr(env, "_eval_fns", None)
    if fns is None:  # compile once per env, reuse across controllers
        fns = env._eval_fns = (
            jax.jit(jax.vmap(env.reset)),
            jax.jit(jax.vmap(env.step)),
            jax.jit(jax.vmap(env.sim.privileged)),
            jax.jit(jax.vmap(lambda k, lvl, y: env.reset(k, level=lvl, yaw=y))),
        )
    reset, step, priv, reset_at = fns
    stateful = hasattr(policy, "init_carry")
    carry = policy.init_carry(n) if stateful else None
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
    keys0 = jax.random.split(jax.random.PRNGKey(seed), n)
    if level is None:
        st = reset(keys0)
    else:  # same spawn spots, re-faced: yaw = (towards the centre along x) - (command direction)
        level = jp.asarray(level, jp.int32)
        x = np.asarray(reset_at(keys0, level, jp.full(n, jp.nan)).sim.data.qpos[:, 0])
        c0 = np.asarray(cmd_at(0))
        t = env.sim.terrain
        yaw = np.where(x < (t.x[0] + t.x[-1]) / 2, 0.0, np.pi) - np.arctan2(c0[:, 1], c0[:, 0])
        yaw = np.where(np.hypot(c0[:, 0], c0[:, 1]) > 0, yaw, np.nan)
        st = reset_at(keys0, level, jp.asarray(yaw, jp.float32))
    st = pin(st, 0, True)
    # commanded travel direction in the world (heading hold keeps it); progress
    # is measured along it from the start, frozen where an episode ended
    yaw0 = _yaw(st.sim.data.qpos[:, 3:7])
    c0 = jp.asarray(cmd_at(0), jp.float32)
    c_world = jp.stack(
        [
            jp.cos(yaw0) * c0[:, 0] - jp.sin(yaw0) * c0[:, 1],
            jp.sin(yaw0) * c0[:, 0] + jp.cos(yaw0) * c0[:, 1],
        ],
        -1,
    )
    xy0 = st.sim.data.qpos[:, :2]
    xy = xy0
    stall = jax.vmap(
        lambda d: env.sim.cfg.servo.stall_torque_at(d["voltage"]) * d["joint_strength"]
    )
    fallen = jp.zeros(n, bool)
    edge = jp.zeros(n, bool)
    t_fall = jp.full(n, jp.nan)

    @jax.jit
    def sample(st, p, alive):
        """Per-env metrics of one period, zero for envs that are out."""
        v, w = p["base_linvel"], p["base_angvel"]
        contact = p["foot_contact"]
        slip = jp.sum(contact * jp.linalg.norm(p["foot_vel"][..., :2], axis=-1), -1) / jp.maximum(
            jp.sum(contact, -1), 1.0
        )
        cmd_s = st.info["cmd_s"]  # the (ramped) command the env actually applied
        raw = st.info["cmd"]  # the stick command before ramping (responsiveness)
        values = {
            "vx": v[:, 0],
            "vy": v[:, 1],
            "wz": w[:, 2],
            "qacc": jp.mean(st.sim.qacc_sq, -1),
            "rp": jp.sum(jp.square(w[:, :2]), -1),
            "vz": jp.square(v[:, 2]),
            "slip": slip,
            "err_lin": jp.sum(jp.square(v[:, :2] - cmd_s[:, :2]), -1),
            "err_wz": jp.square(w[:, 2] - cmd_s[:, 2]),
            "err_raw_lin": jp.sum(jp.square(v[:, :2] - raw[:, :2]), -1),
            "err_raw_wz": jp.square(w[:, 2] - raw[:, 2]),
            "h": p["base_height"],
            **{f"c{i}": contact[:, i] for i in range(4)},
            "sat": jp.mean(jp.abs(p["torque"]) >= 0.99 * stall(p["domain"]), -1),
            "cnt": jp.ones(n),
        }
        return {k: jp.where(alive, x, 0.0) for k, x in values.items()}

    add = jax.jit(lambda total, x: jax.tree_util.tree_map(jp.add, total, x))
    acc = None
    turned = np.zeros(n)  # rad, integral of the commanded yaw rate
    for t in range(steps - 1):  # stop before the episode's time-out reset
        prev = st
        if stateful:
            action, carry = policy(st.obs["actor"], carry, st.done | st.truncation)
        else:
            action = act(st.obs["actor"])
        turned += np.asarray(cmd_at(t))[:, 2] * dt
        st = pin(step(st, action), t + 1, False)
        new_fall = st.done & ~fallen & ~edge
        t_fall = jp.where(new_fall, (t + 1) * dt, t_fall)
        fallen = fallen | new_fall
        edge = edge | (st.truncation & ~fallen)
        # last position before the episode ended (an auto-reset teleports)
        xy = jp.where((fallen | edge)[:, None], xy, prev.sim.data.qpos[:, :2])
        if t >= w0:
            now = sample(st, priv(st.sim), ~(fallen | edge))
            acc = now if acc is None else add(acc, now)
    out = {k: np.asarray(v) / np.maximum(np.asarray(acc["cnt"]), 1) for k, v in acc.items()}
    xy = jp.where((fallen | edge)[:, None], xy, st.sim.data.qpos[:, :2])
    speed = jp.linalg.norm(c_world, axis=-1)
    out["prog"] = np.array(
        jp.sum((xy - xy0) * c_world, -1) / jp.maximum(speed, 1e-9) ** 2 / ((steps - 1) * dt)
    )
    out["prog"][np.asarray(speed) == 0] = np.nan
    out["xy"] = np.asarray(xy)  # where each episode ended (or the final position)
    out["edge"] = np.asarray(edge)
    out["fallen"] = np.asarray(fallen)
    out["t_fall"] = np.asarray(t_fall)
    yaw = np.asarray(_yaw(st.sim.data.qpos[:, 3:7]))
    out["yaw"] = np.degrees(np.abs(yaw))
    off = yaw - np.asarray(yaw0) - turned
    out["yaw_err"] = np.degrees(np.abs(np.arctan2(np.sin(off), np.cos(off))))
    return out


def summarize(m, labels, cmds):
    """Per-label rows from rollout() output. cmds: (n, 3) nominal commands
    (constant ones give a tracking ratio; schedules use err_lin/err_wz)."""
    labels, cmds = np.asarray(labels), np.asarray(cmds)
    rows = []
    for label in dict.fromkeys(labels):  # keep first-seen order
        sel = labels == label
        alive = sel & ~m["fallen"]

        def g(k, alive=alive):
            return m[k][alive].mean() if alive.any() else np.nan

        c = cmds[sel][0]
        const = np.all(cmds[sel] == c)
        axis = int(np.argmax(np.abs(c))) if const and np.any(c) else None
        v = [g("vx"), g("vy"), g("wz")]
        rows.append(
            dict(
                cmd=str(label),
                fall=100.0 * m["fallen"][sel].mean(),
                t_fall=np.nanmean(m["t_fall"][sel]) if m["fallen"][sel].any() else np.nan,
                track=(v[axis] / c[axis]) if axis is not None else np.nan,
                vx=v[0],
                vy=v[1],
                wz=v[2],
                yaw=m["yaw"][alive].mean() if alive.any() and const and c[2] == 0 else np.nan,
                yaw_err=g("yaw_err"),
                err_lin=np.sqrt(g("err_lin")),
                err_wz=np.sqrt(g("err_wz")),
                err_raw_lin=np.sqrt(g("err_raw_lin")),
                err_raw_wz=np.sqrt(g("err_raw_wz")),
                qacc=np.sqrt(g("qacc")),
                rp=np.sqrt(g("rp")),
                vz=np.sqrt(g("vz")),
                slip=g("slip"),
                height=g("h"),
                contact=[g(f"c{i}") for i in range(4)],
                prog=np.nanmean(m["prog"][sel])
                if "prog" in m and np.isfinite(m["prog"][sel]).any()
                else np.nan,
                sat=100.0 * g("sat") if "sat" in m else np.nan,
                edge=100.0 * m["edge"][sel].mean() if "edge" in m else 0.0,
            )
        )
    return rows


def print_rows(title, rows, h_nom=None):
    """Print the table; returns its text (for --out)."""
    lines = [
        f"[{title}]",
        f"  {'cmd':11s} {'fall%':>5s} {'track':>6s} {'vx':>6s} {'vy':>6s} {'wz':>6s} "
        f"{'yaw°':>6s} {'qacc':>7s} {'rp_rate':>7s} {'vz':>6s} {'slip':>6s}",
    ]
    for r in rows:
        lines.append(
            f"  {r['cmd']:11s} {r['fall']:5.1f} {r['track']:6.2f} {r['vx']:+6.2f} "
            f"{r['vy']:+6.2f} {r['wz']:+6.2f} {r['yaw']:6.1f} {r['qacc']:7.1f} "
            f"{r['rp']:7.3f} {r['vz']:6.3f} {r['slip']:6.3f}"
        )
    walk = [r for r in rows if r["cmd"] != "stand"]
    lines.append(
        f"  {'MEAN walk':11s} {np.nanmean([r['fall'] for r in walk]):5.1f} "
        f"{np.nanmean([r['track'] for r in walk]):6.2f} {'':6s} {'':6s} {'':6s} "
        f"{np.nanmean([r['yaw'] for r in walk]):6.1f} {np.nanmean([r['qacc'] for r in walk]):7.1f} "
        f"{np.nanmean([r['rp'] for r in walk]):7.3f} {np.nanmean([r['vz'] for r in walk]):6.3f} "
        f"{np.nanmean([r['slip'] for r in walk]):6.3f}"
    )
    for r in rows:
        if r["cmd"] == "stand":
            nom = f" (nominal {h_nom * 1000:.1f})" if h_nom else ""
            lines.append(
                f"  stand pose: height {r['height'] * 1000:.1f} mm{nom}, feet in contact "
                f"FL FR BL BR {' '.join(f'{c:.2f}' for c in r['contact'])}"
            )
    text = "\n".join(lines)
    print("\n" + text, flush=True)
    return text


def print_turn_rows(title, rows, cmds):
    """Yaw-rate table; returns its text (for --out)."""
    lines = [
        f"[{title}: turning]",
        f"  {'cmd':13s} {'fall%':>5s} {'wz cmd':>6s} {'wz':>6s} {'ratio':>6s} {'vx':>6s} {'err_wz':>6s}",
    ]
    for r, c in zip(rows, cmds, strict=True):
        lines.append(
            f"  {r['cmd']:13s} {r['fall']:5.1f} {c[2]:+6.2f} {r['wz']:+6.2f} "
            f"{r['wz'] / c[2]:6.2f} {r['vx']:+6.2f} {r['err_wz']:6.3f}"
        )
    text = "\n".join(lines)
    print("\n" + text, flush=True)
    return text


def run_commands(cfg, n_per, policy, commands, seed=0):
    """n_per envs per (label, command, hold) entry. -> (rows, env)."""
    from scout_rl.loco.env import LocoEnv

    labels = [c[0] for c in commands for _ in range(n_per)]
    cmds = np.array([c[1] for c in commands for _ in range(n_per)], np.float32)
    hold = np.array([c[2] for c in commands for _ in range(n_per)])
    env = LocoEnv(cfg, len(labels))
    return summarize(rollout(env, policy, lambda t: cmds, hold, seed=seed), labels, cmds), env


def eval_loco(cfg, n_per, policy=None, title="loco"):
    """-> (rows, printed table text)."""
    rows, env = run_commands(cfg, n_per, policy, COMMANDS)
    return rows, print_rows(title, rows, env.h_nom)


def eval_turn(cfg, n_per, policy=None, title="loco"):
    """Yaw-rate tracking on TURN_COMMANDS. -> (rows, printed table text)."""
    rows, _ = run_commands(cfg, n_per, policy, TURN_COMMANDS)
    return rows, print_turn_rows(title, rows, [c[1] for c in TURN_COMMANDS])


def eval_terrain(cfg, n_per, policy=None, title="loco"):
    """Per level of the held-out map, for each TERRAIN_COMMANDS entry.
    -> (rows {command: [row per level]}, printed text)."""
    from scout_rl.loco.env import LocoEnv
    from scout_rl.sim.config import TerrainConfig

    cfg = replace(cfg, sim=replace(cfg.sim, terrain=TerrainConfig(seed=EVAL_TERRAIN_SEED)))
    L = cfg.sim.terrain.levels
    cells = [(c, lv) for c in TERRAIN_COMMANDS for lv in range(L)]
    labels = [f"{c[0]}|{lv}" for c, lv in cells for _ in range(n_per)]
    cmds = np.array([c[1] for c, _ in cells for _ in range(n_per)], np.float32)
    hold = np.array([c[2] for c, _ in cells for _ in range(n_per)])
    level = np.array([lv for _, lv in cells for _ in range(n_per)])
    env = LocoEnv(cfg, len(labels))
    rows = summarize(rollout(env, policy, lambda t: cmds, hold, level=level), labels, cmds)
    by_cmd = {c[0]: rows[i * L : (i + 1) * L] for i, c in enumerate(TERRAIN_COMMANDS)}

    lines = [f"[{title}: terrain seed {EVAL_TERRAIN_SEED}, {n_per} per level]"]
    head = (
        f"  {'level':>5s} {'fall%':>5s} {'edge%':>5s} {'prog':>5s} {'track':>6s} {'slip':>6s} "
        f"{'sat%':>5s} {'vz':>6s} {'rp_rate':>7s} {'qacc':>7s} {'height':>6s}"
    )
    for name, rs in by_cmd.items():
        lines += [f"  -- {name}", head]
        for lv, r in enumerate(rs):
            lines.append(
                f"  {lv:5d} {r['fall']:5.1f} {r['edge']:5.1f} {r['prog']:5.2f} {r['track']:6.2f} "
                f"{r['slip']:6.3f} {r['sat']:5.1f} {r['vz']:6.3f} {r['rp']:7.3f} {r['qacc']:7.1f} "
                f"{r['height'] * 1000:6.1f}"
            )

        def mean(k, rs=rs):
            v = np.array([r[k] for r in rs])
            return np.mean(v[np.isfinite(v)]) if np.isfinite(v).any() else np.nan

        lines.append(
            f"  {'MEAN':>5s} {mean('fall'):5.1f} {mean('edge'):5.1f} {mean('prog'):5.2f} "
            f"{mean('track'):6.2f} {mean('slip'):6.3f} {mean('sat'):5.1f} {mean('vz'):6.3f} "
            f"{mean('rp'):7.3f} {mean('qacc'):7.1f} {mean('height') * 1000:6.1f}"
        )
    text = "\n".join(lines)
    print("\n" + text, flush=True)
    return by_cmd, text


def load_loco_policy(ckpt):
    from scout_rl.loco.networks import load_actor

    return load_actor(ckpt)


def main():
    from scout_rl.loco.config import LocoConfig

    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="")
    p.add_argument("--open-loop", action="store_true")
    p.add_argument(
        "--per-cmd",
        type=int,
        default=None,
        help="envs per command (per command and level with --terrain); default 32 / 64",
    )
    p.add_argument(
        "--terrain",
        action="store_true",
        help="per-level table on the held-out terrain map instead of the flat commands",
    )
    p.add_argument(
        "--turn", action="store_true", help="yaw-rate table (slow turns) instead of the walk table"
    )
    p.add_argument("--nominal", action="store_true", help="no randomization/pushes")
    p.add_argument(
        "--v2-conditions",
        action="store_true",
        help="evaluate under loco_v2's training randomization (the normal-controls bar)",
    )
    p.add_argument("--out", default="", help="also write the table(s) to this file")
    p.add_argument(
        "--act-wz-weight", type=float, default=None, help="override the checkpoint's gait value"
    )
    args = p.parse_args()

    cfg = LocoConfig()
    if args.v2_conditions:
        from scout_rl.loco.config import v2_conditions

        cfg = v2_conditions(cfg)
    if args.nominal:
        cfg = replace(cfg, sim=replace(cfg.sim, randomize=False, pushes=False))
    if args.per_cmd is None:
        args.per_cmd = 64 if args.terrain else 32
    run = eval_terrain if args.terrain else eval_turn if args.turn else eval_loco
    tables = []
    if args.open_loop:
        tables.append(run(cfg, args.per_cmd, None, "generator only (zero action)")[1])
    if args.ckpt:
        tables.append(
            run(
                config_for(args.ckpt, cfg, args.act_wz_weight),
                args.per_cmd,
                load_loco_policy(args.ckpt),
                f"policy {args.ckpt}",
            )[1]
        )
    if args.out and tables:
        flags = " ".join(
            f"--{k.replace('_', '-')}"
            for k in ("v2_conditions", "nominal", "open_loop", "terrain", "turn")
            if getattr(args, k)
        )
        with open(args.out, "w") as f:
            f.write(
                f"# evaluate {flags} --per-cmd {args.per_cmd} ({time.strftime('%Y-%m-%d %H:%M')})\n"
            )
            f.write("\n\n".join(tables) + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
