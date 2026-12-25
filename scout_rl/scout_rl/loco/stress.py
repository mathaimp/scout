"""Stress tests: where does the policy (and the bare generator) break?

    python -m scout_rl.loco.stress --ckpt checkpoints/<run>/ckpt_<steps>.npz [--groups A1,A4] [--per 8]

Groups (each runs in its own subprocess — one env per process fits the
4 GB GPU; sub-scenarios are slices of one batch with per-env domain
parameters pinned every step):
  A1..A8  one parameter at a time, beyond the training range
  B       worst-case corners of the training box
  C       command extremes, 60 s, under training randomization + pushes
Every scenario runs the policy AND the generator (zero action). Results:
console tables + logs/stress/<run>_<ckpt>/<group>.json + summary.md.
No pass/fail — reported only.
"""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import replace

# JAX's default grabs 75% of the GPU at first use, which starves warp's own
# buffers here (a stress group peaks at ~0.4 GB without it). Must be set
# before jax is imported; inherited by the per-group subprocesses.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import warp as wp

wp.config.log_level = wp.LOG_WARNING  # no init banner or per-module "load ... took X ms" lines
wp.init()
import jax.numpy as jp

from scout_rl.loco.config import LocoConfig
from scout_rl.sim import domain as dom_fn
from scout_rl.sim import imu as imu_fn

DEG = np.pi / 180.0
MS = 1e-3

A_CMDS = [  # (label, [vx, vy, wz], heading hold)
    ("stand", [0.0, 0.0, 0.0], False),
    ("fwd .5 hdg", [0.5, 0.0, 0.0], True),
    ("back .3", [-0.3, 0.0, 0.0], False),
    ("left .25", [0.0, 0.25, 0.0], False),
    ("yaw .5", [0.0, 0.0, 0.5], False),
]
HOLD_CMDS = [  # compass group: every walking command uses heading hold
    ("stand", [0.0, 0.0, 0.0], False),
    ("fwd .5 hdg", [0.5, 0.0, 0.0], True),
    ("back .3 hdg", [-0.3, 0.0, 0.0], True),
    ("left .25 hdg", [0.0, 0.25, 0.0], True),
]


def _offsets(r):  # fixed-seed random signs, magnitude r on every joint
    return r * np.where(np.random.default_rng(7).random(12) < 0.5, -1.0, 1.0)


def _lag(tau):
    return float(imu_fn.lag_alpha(tau, LocoConfig().sim.physics_dt))


def _steps(seconds):
    return int(round(seconds / LocoConfig().sim.physics_dt))


WEAK = {
    "voltage": 5.0,
    "kp_factor": 0.8,
    "mass_scale": 1.1,
    "base_mass_delta": 0.2,
    "action_delay": _steps(0.086),
    "floor_friction": 0.4,
    "frictionloss_scale": 1.6,
    "deadband": np.full(12, 0.012),
    "joint_offset": _offsets(0.05),
}
SLUGGISH = {
    "gravity_alpha": _lag(0.030),
    "imu_delay": _steps(0.010),
    "gyro_bias": np.array([0.02, -0.02, 0.02]),
    "imu_tilt": np.array([1.414, 1.414]) * DEG,
    "compass_wander": 3 * DEG,
    "compass_noise": 1 * DEG,
    "compass_jump_rate": 0.05,
}


def _one_weak(joint, strength):  # one servo weakened, the other 11 healthy
    s = np.ones(12)
    s[joint] = strength
    return {"joint_strength": s}


# joint order per leg [hip, upper, lower]; legs FL FR BL BR
WEAK_JOINTS = {"FL hip": 0, "FL upper": 1, "FL knee": 2, "BL knee": 8}


def _sweep(key, values, fmt, f=lambda v: v):
    return [(fmt.format(v), {key: f(v)}) for v in values]


# group: scenarios [(label, overrides)], commands, static config tweaks
GROUPS = {
    "A1": dict(
        desc="latency (command -> servo)",
        cmds=A_CMDS,
        scen=[("nominal", {})]
        + _sweep(
            "action_delay",
            [0, 20, 40, 66, 76, 86, 100, 120, 150],
            "{} ms",
            lambda ms: _steps(ms * MS),
        ),
    ),
    "A2": dict(
        desc="servo strength / friction",
        cmds=A_CMDS,
        scen=[("nominal", {})]
        + _sweep("voltage", [5.0, 4.5, 4.0], "{} V")
        + _sweep("kp_factor", [0.6, 0.8, 1.2, 1.4], "stiff x{}")
        + _sweep("frictionloss_scale", [1.6, 2.5], "gear fric x{}"),
    ),
    "A3": dict(
        desc="body mass / COM",
        cmds=A_CMDS,
        scen=[("nominal", {})]
        + _sweep("mass_scale", [1.1, 1.2, 1.3], "mass x{}")
        + _sweep("base_mass_delta", [0.2, 0.5], "payload +{} kg")
        + [
            ("COM +3cm x", {"com_shift": np.array([0.03, 0, 0])}),
            ("COM -3cm x", {"com_shift": np.array([-0.03, 0, 0])}),
            ("COM +3cm y", {"com_shift": np.array([0, 0.03, 0])}),
        ],
    ),
    "A4": dict(
        desc="floor friction",
        cmds=A_CMDS,
        scen=[("nominal", {})] + _sweep("floor_friction", [1.5, 0.4, 0.3, 0.25, 0.2], "mu {}"),
    ),
    "A5": dict(
        desc="servo calibration / deadband",
        cmds=A_CMDS,
        scen=[("nominal", {})]
        + _sweep("joint_offset", [2.9, 5.0, 7.0], "offset ±{}°", lambda d: _offsets(d * DEG))
        + _sweep("deadband", [0.69, 1.0, 1.5, 2.0], "deadband {}°", lambda d: np.full(12, d * DEG)),
    ),
    "A6": dict(
        desc="IMU errors",
        cmds=A_CMDS,
        scen=[("nominal", {})]
        + _sweep("gyro_bias", [0.02, 0.05], "gyro bias {}", lambda b: np.array([b, -b, b]))
        + _sweep(
            "imu_tilt", [2, 5], "mount tilt {}°", lambda d: np.array([d, d]) * DEG / np.sqrt(2)
        )
        + _sweep("gravity_alpha", [30, 60], "grav lag {} ms", lambda ms: _lag(ms * MS))
        + _sweep("imu_delay", [10, 20], "imu delay {} ms", lambda ms: _steps(ms * MS)),
    ),
    "A6b": dict(desc="IMU noise x2.5 (static)", cmds=A_CMDS, scen=[("noise x2.5", {})], noise=2.5),
    "A7": dict(
        desc="compass (heading hold)",
        cmds=HOLD_CMDS,
        scen=[("nominal", {})]
        + _sweep("compass_wander", [3, 6], "wander {}°", lambda d: d * DEG)
        + _sweep("compass_jump_rate", [0.05, 0.2], "jumps {}/s"),
    ),
    "B": dict(
        desc="corners of the training box (pushes on)",
        cmds=A_CMDS,
        pushes=0.3,
        scen=[
            ("nominal", {}),
            ("weak robot", WEAK),
            ("sluggish IMU", SLUGGISH),
            ("weak + sluggish", {**WEAK, **SLUGGISH}),
            ("strong & fast", {"voltage": 7.4, "kp_factor": 1.2, "action_delay": _steps(0.066)}),
        ],
    ),
    "D1": dict(
        desc="one weak / failing servo",
        cmds=A_CMDS,
        scen=[("nominal", {})]
        + [
            (f"{name} {'limp' if s == 0 else f'{int(s * 100)}%'}", _one_weak(j, s))
            for name, j in WEAK_JOINTS.items()
            for s in (0.7, 0.5, 0.3, 0.0)
        ],
    ),
    "D2": dict(
        desc="delay jitter / dropped command packets",
        cmds=A_CMDS,
        scen=[("nominal", {})]
        + _sweep("delay_jitter", [10, 20, 40], "jitter +0-{} ms", lambda ms: _steps(ms * MS))
        + _sweep("drop_prob", [0.05, 0.10, 0.20], "drops {:.0%}")
        + [
            ("jitter 20 ms + drops 10%", {"delay_jitter": _steps(0.020), "drop_prob": 0.10}),
            ("jitter 40 ms + drops 20%", {"delay_jitter": _steps(0.040), "drop_prob": 0.20}),
        ],
    ),
    "D3": dict(
        desc="voltage sag under load",
        cmds=A_CMDS,
        scen=[("nominal", {})]
        + _sweep("voltage_sag", [0.5, 1.0, 1.5, 2.0], "sag {} V @7.4")
        + [
            ("6.0 V + sag 1.0", {"voltage": 6.0, "voltage_sag": 1.0}),
            ("6.0 V + sag 1.5", {"voltage": 6.0, "voltage_sag": 1.5}),
            ("5.0 V + sag 1.0", {"voltage": 5.0, "voltage_sag": 1.0}),
        ],
    ),
    "D4": dict(
        desc="foot contact softness x floor friction",
        cmds=A_CMDS,
        scen=[("nominal", {})]
        + [
            (
                f"{'soft' if s < 1 else 'hard'} x{s} mu {mu}",
                {"foot_contact_scale": s, "floor_friction": mu},
            )
            for mu in (1.0, 1.5)
            for s in (0.25, 0.5, 2.0, 4.0)
        ]
        + [("authored mu 1.5", {"floor_friction": 1.5})],
    ),
    "C": dict(
        desc="command extremes (60 s, training DR + pushes)",
        schedule=True,
        pushes=0.3,
        seconds=60.0,
        window=1.0,
    ),
}
for v in (0.5, 0.25):  # command shaping variants (absolute ramp_v m/s^2; ramp_wz = 2x)
    GROUPS[f"C_ramp{v}"] = dict(GROUPS["C"], desc=f"command extremes, ramp {v} m/s^2", ramp=v)
for v in (0.3, 0.5, 0.8, 1.0):  # push magnitude is static config -> one group each
    GROUPS[f"A8_{v}"] = dict(
        desc=f"pushes ±{v} m/s", cmds=A_CMDS, scen=[(f"push {v}", {})], pushes=v
    )

C_SCHEDULES = [
    "reversal ±",
    "stop-go 1s",
    "fwd.6+yaw.8",
    "left.3+yaw.8",
    "fwd.6+left.3",
    "twitchy 0.2s",
    "straight 60s hdg",
]


def group_config(g):
    cfg = LocoConfig()
    if "ramp" in g:  # joystick shaping is identical on the robot -> a pure config knob
        cfg = replace(cfg, cmd=replace(cfg.cmd, ramp_v=g["ramp"], ramp_wz=2.0 * g["ramp"]))
    sim = cfg.sim
    if g.get("schedule"):  # C: keep training randomization
        dom = replace(sim.domain, push_vel_range=g.get("pushes", 0.3))
        sim = replace(sim, randomize=True, pushes=True, domain=dom)
        return replace(cfg, sim=sim, episode_s=g["seconds"] + 10.0)
    # A/B: domain pinned per env every step; widen the delay ranges only so
    # the ring buffers can hold the largest swept latency
    dom = replace(
        sim.domain,
        action_delay_range_s=(0.066, 0.150),
        imu_delay_range_s=(0.0, 0.020),
        push_vel_range=g.get("pushes", 0.3),
    )
    imu = sim.imu
    if "noise" in g:
        imu = replace(
            imu,
            gyro_noise=imu.gyro_noise * g["noise"],
            gravity_noise=imu.gravity_noise * g["noise"],
        )
    sim = replace(sim, randomize=True, pushes="pushes" in g, domain=dom, imu=imu)
    return replace(cfg, sim=sim)


def build_constant(g, cfg, per):
    """A/B: (labels, cmds, hold, domain arrays) for scenarios x commands x per."""
    labels, cmds, hold, over = [], [], [], []
    for sname, ov in g["scen"]:
        for cname, c, h in g["cmds"]:
            for _ in range(per):
                labels.append(f"{sname} | {cname}")
                cmds.append(c)
                hold.append(h)
                over.append(ov)
    nom = dom_fn.nominal_domain(cfg.sim)
    n = len(labels)
    dom = {k: np.broadcast_to(np.asarray(v), (n,) + np.shape(v)).copy() for k, v in nom.items()}
    for i, ov in enumerate(over):
        for k, v in ov.items():
            dom[k][i] = v
    dom = {k: jp.asarray(v, dtype=nom[k].dtype) for k, v in dom.items()}
    return labels, np.array(cmds, np.float32), np.array(hold), dom


def build_schedule(g, cfg, per):
    """C: per-step command table (steps, n, 3), labels, hold."""
    c = cfg.cmd
    dt = cfg.sim.control_dt
    steps = int(round(g["seconds"] / dt))
    t = np.arange(steps) * dt
    sched, labels, hold = [], [], []
    rng = np.random.default_rng(3)
    for name in C_SCHEDULES:
        if name == "reversal ±":  # alternate +0.6 / -0.4 every 3 s
            col = np.where((t // 3.0) % 2 == 0, 0.6, -0.4)
            s = np.stack([col, 0 * t, 0 * t], -1)[:, None].repeat(per, 1)
        elif name == "stop-go 1s":
            col = np.where((t // 1.0) % 2 == 0, 0.5, 0.0)
            s = np.stack([col, 0 * t, 0 * t], -1)[:, None].repeat(per, 1)
        elif name == "twitchy 0.2s":  # new random command every 0.2 s, per env
            k = int(round(0.2 / dt))
            draws = np.stack(
                [
                    rng.uniform(*c.vx_range, (steps // k + 1, per)),
                    rng.uniform(*c.vy_range, (steps // k + 1, per)),
                    rng.uniform(*c.wz_range, (steps // k + 1, per)),
                ],
                -1,
            )
            s = np.repeat(draws, k, axis=0)[:steps]
        else:
            const = {
                "fwd.6+yaw.8": [0.6, 0, 0.8],
                "left.3+yaw.8": [0, 0.3, 0.8],
                "fwd.6+left.3": [0.6, 0.3, 0],
                "straight 60s hdg": [0.5, 0, 0],
            }[name]
            s = np.broadcast_to(np.array(const, np.float32), (steps, per, 3))
        sched.append(s)
        labels += [name] * per
        hold += [name.endswith("hdg")] * per
    sched = np.concatenate(sched, axis=1).astype(np.float32)
    return labels, sched, np.array(hold)


def aggregate(rows, scen_names):
    """Per-scenario summary over its commands."""
    out = []
    for s in scen_names:
        rs = [r for r in rows if r["cmd"].split(" | ")[0] == s]
        walk = [r for r in rs if not r["cmd"].endswith("stand")]
        stand = [r for r in rs if r["cmd"].endswith("stand")]

        def nm(key, sub):
            return float(np.nanmean([r[key] for r in sub])) if sub else float("nan")

        hdg = [r for r in rs if "hdg" in r["cmd"]]
        out.append(
            dict(
                scenario=s,
                fall=nm("fall", rs),
                t_fall=nm("t_fall", rs)
                if any(not np.isnan(r["t_fall"]) for r in rs)
                else float("nan"),
                track=nm("track", [r for r in walk if not np.isnan(r["track"])]),
                yaw_hold=nm("yaw", hdg),
                err_lin=nm("err_lin", walk),
                err_wz=nm("err_wz", walk),
                err_raw_lin=nm("err_raw_lin", walk),
                err_raw_wz=nm("err_raw_wz", walk),
                qacc=nm("qacc", walk),
                rp=nm("rp", walk),
                vz=nm("vz", walk),
                slip=nm("slip", walk),
                stand_rp=nm("rp", stand),
            )
        )
    return out


COLS = [
    ("fall", "fall%", "{:5.1f}"),
    ("t_fall", "t_fall", "{:5.1f}"),
    ("track", "track", "{:5.2f}"),
    ("yaw_hold", "hdg°", "{:5.1f}"),
    ("err_lin", "e_lin", "{:5.2f}"),
    ("err_wz", "e_wz", "{:5.2f}"),
    ("err_raw_lin", "eraw_lin", "{:5.2f}"),
    ("err_raw_wz", "eraw_wz", "{:5.2f}"),
    ("rp", "rp", "{:5.2f}"),
    ("qacc", "qacc", "{:5.0f}"),
    ("slip", "slip", "{:5.3f}"),
    ("stand_rp", "standrp", "{:5.3f}"),
]


def table(name, desc, pol, gen):
    """Markdown table, each cell 'policy / generator'."""
    lines = [
        f"### {name} — {desc}",
        "",
        "| scenario | " + " | ".join(h for _, h, _ in COLS) + " |",
        "|---|" + "---|" * len(COLS),
    ]
    for p, g in zip(pol, gen, strict=True):
        cells = []
        for k, _, f in COLS:
            fp = "—" if np.isnan(p[k]) else f.format(p[k]).strip()
            fg = "—" if np.isnan(g[k]) else f.format(g[k]).strip()
            cells.append(f"{fp} / {fg}")
        lines.append(f"| {p['scenario']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_jsonable(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if np.isnan(x) else float(x)
    return x


def run_policies(name, ckpt, per, policies, act_wz_weight=None, seed=0):
    """One group for each of `policies` {name: policy or None (generator)}, all on the
    gait of `ckpt`. -> {name: dict(rows=per command, summary=per scenario)}"""
    from scout_rl.loco.env import LocoEnv
    from scout_rl.loco.evaluate import config_for, rollout, summarize

    g = GROUPS[name]
    cfg = config_for(ckpt, group_config(g), act_wz_weight)
    n = per * 4 * len(C_SCHEDULES) if g.get("schedule") else len(g["scen"]) * len(g["cmds"]) * per
    env = LocoEnv(cfg, n)
    if g.get("schedule"):
        labels, sched, hold = build_schedule(g, cfg, per * 4)

        def cmd_at(t):
            return sched[min(t, len(sched) - 1)]

        # envs whose command changes over time get NaN so summarize() treats
        # them as schedules (RMS error, no tracking ratio / heading drift)
        cmds_nominal = sched[0].copy()
        cmds_nominal[~np.all(sched == sched[:1], axis=(0, 2))] = np.nan
        override, scen_names = None, C_SCHEDULES
    else:
        labels, cmds, hold, dom = build_constant(g, cfg, per)

        def cmd_at(t):
            return cmds

        cmds_nominal = cmds

        def override(st):
            return st._replace(sim=st.sim._replace(domain=dom))

        scen_names = [s for s, _ in g["scen"]]

    assert len(labels) == n, (len(labels), n)
    kw = dict(seconds=g.get("seconds", 10.0), window_s=g.get("window", 3.0), override=override)
    res = {}
    for who, pol in policies.items():
        m = rollout(env, pol, cmd_at, hold, seed=seed, **kw)
        rows = summarize(m, labels, cmds_nominal)
        res[who] = dict(rows=rows, summary=aggregate(rows, scen_names))
    return res


def run_group(name, ckpt, per, outdir, act_wz_weight=None):
    from scout_rl.loco.networks import load_actor

    g = GROUPS[name]
    policies = {"policy": load_actor(ckpt), "generator": None}
    res = run_policies(name, ckpt, per, policies, act_wz_weight)
    md = table(name, g["desc"], res["policy"]["summary"], res["generator"]["summary"])
    print("\n" + md, flush=True)
    with open(os.path.join(outdir, f"{name}.json"), "w") as f:
        json.dump(_jsonable({"group": name, "desc": g["desc"], "ckpt": ckpt, **res}), f, indent=1)
    with open(os.path.join(outdir, f"{name}.md"), "w") as f:
        f.write(md)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--groups", default=",".join(GROUPS), help=f"subset of {','.join(GROUPS)}")
    p.add_argument("--per", type=int, default=8, help="envs per scenario x command (C uses 4x)")
    p.add_argument("--outdir", default="")
    p.add_argument(
        "--act-wz-weight", type=float, default=None, help="override the checkpoint's gait value"
    )
    p.add_argument("--_one", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()

    run_name = os.path.basename(os.path.dirname(os.path.abspath(args.ckpt)))
    stem = os.path.splitext(os.path.basename(args.ckpt))[0]
    outdir = args.outdir or os.path.join("logs", "stress", f"{run_name}_{stem}")
    os.makedirs(outdir, exist_ok=True)
    groups = [s.strip() for s in args.groups.split(",") if s.strip()]
    unknown = [s for s in groups if s not in GROUPS]
    assert not unknown, f"unknown groups {unknown}; choose from {list(GROUPS)}"

    if args._one:
        run_group(groups[0], args.ckpt, args.per, outdir, args.act_wz_weight)
        return
    for gname in groups:  # one subprocess per group (GPU memory)
        print(f"=== group {gname}: {GROUPS[gname]['desc']}", flush=True)
        r = subprocess.run(
            [
                sys.executable,
                "-m",
                "scout_rl.loco.stress",
                "--ckpt",
                args.ckpt,
                "--groups",
                gname,
                "--per",
                str(args.per),
                "--outdir",
                outdir,
                "--_one",
            ]
            + ([] if args.act_wz_weight is None else ["--act-wz-weight", str(args.act_wz_weight)])
        )
        if r.returncode != 0:
            print(f"group {gname} FAILED (exit {r.returncode})", flush=True)
    # summary of everything present in outdir (partial reruns update it)
    parts = [
        f"# Stress test — `{args.ckpt}`",
        "",
        "Each cell: **policy / generator** (zero action). fall% = episodes that fell; "
        "t_fall = mean time of falls (s); track = achieved/commanded (constant commands); "
        "hdg° = heading drift with heading hold; e_lin/e_wz = RMS tracking error vs the "
        "applied command; rp = roll/pitch rate RMS (rad/s); qacc = joint accel RMS; "
        "standrp = roll/pitch rate while standing.",
        "",
    ]
    for gname in GROUPS:
        f = os.path.join(outdir, f"{gname}.md")
        if os.path.exists(f):
            parts.append(open(f).read())
    with open(os.path.join(outdir, "summary.md"), "w") as f:
        f.write("\n".join(parts))
    print(f"\nsummary: {os.path.join(outdir, 'summary.md')}", flush=True)


if __name__ == "__main__":
    main()
