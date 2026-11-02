"""Policy diagnostics: *why* a policy behaves the way it does.

evaluate = is it good enough (randomized, averaged per command); stress =
where does it break (one factor pushed at a time); diag = mechanisms, in the
nominal sim (no randomization, no pushes) so differences come from the policy.

    python -m scout_rl.loco.diag stand   CKPT|RUN ...   # height, contact per foot, sway at zero command
    python -m scout_rl.loco.diag height  CKPT|RUN ...   # stand / 0.3 / 0.5 m/s: height, z offset per foot, contact, vz
    python -m scout_rl.loco.diag bounce  CKPT|RUN ...   # vertical motion by gait phase, touchdowns, landing point
    python -m scout_rl.loco.diag actions CKPT|RUN ...   # raw (unclipped) policy outputs at stand / 0.3 m/s
    python -m scout_rl.loco.diag rewards CKPT|RUN ...   # weighted reward terms while standing, policy vs z offsets zeroed

CKPT is a .npz; RUN is a checkpoint folder (checkpoints/<run>/: all its
checkpoints, in training order); "zero" is the bare gait generator (zero
action). All commands are fixed (free mode, no resampling); metrics skip the
first 3 s.
"""

import argparse
import glob
import os
import re
from dataclasses import replace

import numpy as np
import warp as wp

wp.config.quiet = True  # no init banner or per-module "load ... took X ms" lines
wp.init()
import jax
import jax.numpy as jp
import mujoco

from scout_rl import constants as C
from scout_rl.loco import gait as gait_fn
from scout_rl.loco.config import LocoConfig, gait_from_ckpt
from scout_rl.loco.env import FOOT_GEOMS, LocoEnv
from scout_rl.loco.networks import load_actor

SKIP = 150  # control steps (3 s) before recording
FEET = "FL FR BL BR"


# ------------------------------------------------------------------ shared
class Nominal:
    """n envs in the nominal sim with jitted reset / step / privileged."""

    def __init__(self, n, gait=None):
        cfg = LocoConfig() if gait is None else replace(LocoConfig(), gait=gait)
        self.cfg = replace(cfg, sim=replace(cfg.sim, randomize=False, pushes=False))
        self.n = n
        self.env = LocoEnv(self.cfg, n)
        self.reset = jax.jit(jax.vmap(self.env.reset))
        self.step = jax.jit(jax.vmap(self.env.step))
        self.priv = jax.jit(jax.vmap(self.env.sim.privileged))

    def pin(self, st, cmd):
        info = dict(st.info)
        info["cmd"] = jp.tile(jp.asarray(cmd, jp.float32), (self.n, 1))
        info["mode"] = jp.zeros_like(info["mode"])
        info["timer"] = jp.full_like(info["timer"], 10**6)
        return st._replace(info=info)

    def run(self, pol, cmd, steps, act_mask=None):
        """Yields (state, action, privileged) for every step t >= SKIP."""
        st = self.pin(self.reset(jax.random.split(jax.random.PRNGKey(0), self.n)), cmd)
        for t in range(steps):
            a = pol(st.obs["actor"])
            if act_mask is not None:
                a = a * act_mask
            st = self.pin(self.step(st, a), cmd)
            if t >= SKIP:
                yield st, a, self.priv(st.sim)


_NOMINAL = {}


def nominal(n, path=None):
    """Nominal(n) on the gait `path` was trained with (default gait for None /
    "zero"); cached, so checkpoints with the same gait share one compile."""
    gait = LocoConfig().gait if path is None else gait_from_ckpt(LocoConfig(), path).gait
    if (n, gait) not in _NOMINAL:
        _NOMINAL[(n, gait)] = Nominal(n, gait)
    return _NOMINAL[(n, gait)]


def expand(targets):
    """Checkpoint paths / run folders / "zero" -> list of (label, path or None)."""
    out = []
    for t in targets:
        if t == "zero":
            out.append(("zero action", None))
        elif os.path.isdir(t):
            files = glob.glob(os.path.join(t, "ckpt_*.npz"))
            files.sort(key=lambda f: int(re.search(r"ckpt_(\d+)", f).group(1)))
            assert files, f"no ckpt_*.npz in {t}"
            out += [(_label(f), f) for f in files]
        else:
            out.append((_label(t), t))
    return out


def _label(path):
    return "/".join(os.path.normpath(path).split(os.sep)[-2:])


def policy(path, n, action_size):
    return (lambda o: jp.zeros((n, action_size))) if path is None else load_actor(path)


# ------------------------------------------------------------------ commands
def cmd_stand(targets):
    """Zero command: body height, fraction of time each foot is in contact
    (a lifted foot = tripod), roll/pitch sway (rad/s)."""
    D = nominal(8)
    for label, path in expand(targets):
        D = nominal(D.n, path)
        pol = policy(path, D.n, D.env.action_size)
        c, h, w = [], [], []
        for _, _, p in D.run(pol, (0.0, 0.0, 0.0), 400):
            c.append(np.asarray(p["foot_contact"]))
            h.append(np.asarray(p["base_height"]))
            w.append(np.asarray(p["base_angvel"][:, :2]))
        c, h, w = np.stack(c), np.stack(h), np.stack(w)
        print(
            f"  {label:42s} height {h.mean() * 1000:5.1f} mm | contact {FEET} {np.round(c.mean((0, 1)), 2)}"
            f" | sway {np.sqrt((w**2).sum(-1).mean()):.3f}",
            flush=True,
        )


def cmd_height(targets):
    """Per command: body height, the policy's z offset per foot (mm, + = foot
    pushed down = body up), contact in the stance / swing phase, vz RMS."""
    D = nominal(16)
    offs = jp.array(D.cfg.gait.offsets)
    phases = jax.jit(jax.vmap(gait_fn.leg_phases, (0, None)))
    print(f"h_nom {D.env.h_nom * 1000:.1f} mm")
    for label, path in expand(targets):
        D = nominal(D.n, path)
        pol = policy(path, D.n, D.env.action_size)
        for name, cmd in (
            ("stand", (0.0, 0.0, 0.0)),
            ("fwd .3", (0.3, 0.0, 0.0)),
            ("fwd .5", (0.5, 0.0, 0.0)),
        ):
            H, DZ, CS, CW, VZ = [], [], [], [], []
            for st, _, p in D.run(pol, cmd, 400):
                H.append(np.asarray(p["base_height"]))
                DZ.append(
                    np.asarray(st.info["act_filt"][:, 2:].reshape(D.n, 4, 3)[..., 2])
                    * D.cfg.gait.res_scale[2]
                )
                c = np.asarray(p["foot_contact"]) > 0.5
                ph = np.asarray(phases(st.info["phi"], offs))
                stance = (ph < D.cfg.gait.duty) | (np.asarray(st.info["act_level"])[:, None] < 0.5)
                CS.append(np.where(stance, c, np.nan))
                CW.append(np.where(~stance, c, np.nan))
                VZ.append(np.asarray(p["base_linvel"][:, 2]))
            H, DZ, CW = np.array(H), np.array(DZ), np.array(CW)
            swing = np.nanmean(CW) if np.isfinite(CW).any() else float("nan")
            print(
                f"  {label[:34]:34s} {name:7s} height {H.mean() * 1000:5.1f} | dz {FEET} "
                f"{np.round(-DZ.mean((0, 1)) * 1000, 1)} mm | contact stance {np.nanmean(CS):.2f} swing {swing:.2f}"
                f" | vz {np.sqrt(np.mean(np.square(VZ))):.3f}",
                flush=True,
            )


def cmd_bounce(targets, speeds=(0.3, 0.5), nbins=10):
    """Where the bounce comes from, walking forward: vz RMS; body-height swing
    over the trot half-cycle (peak-peak of the phase-binned mean); touchdowns:
    foot vz just before contact, peak foot force in the next 3 steps (x body
    weight), where on the cap it lands (fore-aft of the lowest cap point vs the
    foot site, base frame, + = toe); gait outputs (raw df / dh means, RMS
    residual, step frequency). Then vz / height per bin of the half-cycle
    (phi mod 0.5; 0 = the FL/BR pair starts stance)."""
    D = nominal(32)
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    weight = float(m.body_subtreemass[1]) * 9.81
    gids = [m.geom(g).id for g in FOOT_GEOMS]
    verts = []
    for g in gids:
        mid = m.geom_dataid[g]
        verts.append(
            m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]][::4]
        )
    nv = min(len(v) for v in verts)
    V, gids = jp.array(np.stack([v[:nv] for v in verts])), jp.array(gids)
    sim, base_id = D.env.sim, m.body("base").id

    @jax.jit
    @jax.vmap
    def extra(s):
        d = s.data
        w = (
            jp.einsum("fij,fvj->fvi", d.geom_xmat[gids].reshape(4, 3, 3), V)
            + d.geom_xpos[gids][:, None]
        )
        low = w[jp.arange(4), jp.argmin(w[..., 2], -1)]  # lowest cap point, world
        rel = (low - d.site_xpos[sim.foot_site_ids]) @ d.xmat[base_id].reshape(3, 3)
        return {
            "land_x": rel[:, 0],
            "fz": -d.sensordata[sim.foot_force_idx][:, 2],
            "fvz": d.sensordata[sim.foot_linvel_idx][:, 2],
        }

    for label, path in expand(targets):
        D = nominal(D.n, path)
        pol = policy(path, D.n, D.env.action_size)
        for v in speeds:
            r = {k: [] for k in ("vz", "h", "phi", "con", "fvz", "fz", "lx", "a", "res")}
            for st, a, p in D.run(pol, (v, 0.0, 0.0), 500):
                e = extra(st.sim)
                r["vz"].append(p["base_linvel"][:, 2])
                r["h"].append(p["base_height"])
                r["phi"].append(st.info["phi"])
                r["con"].append(p["foot_contact"])
                r["fvz"].append(e["fvz"])
                r["fz"].append(e["fz"])
                r["lx"].append(e["land_x"])
                r["a"].append(a)
                r["res"].append(st.info["act_filt"][:, 2:])
            r = {k: np.asarray(jp.stack(x)) for k, x in r.items()}  # (T, n, ...)
            con = r["con"] > 0.5
            tt, ee, ff = np.nonzero((~con[:-1]) & con[1:])  # touchdown at t + 1
            pre_v = r["fvz"][tt, ee, ff]
            peak = (
                np.array(
                    [
                        r["fz"][t + 1 : t + 4, e, f].max()
                        for t, e, f in zip(tt, ee, ff, strict=True)
                        if t + 4 <= len(r["fz"])
                    ]
                )
                / weight
            )
            land = r["lx"][tt + 1, ee, ff] * 1000
            stance_lx = r["lx"][con] * 1000
            bins = np.minimum(((r["phi"] % 0.5) / 0.5 * nbins).astype(int), nbins - 1)
            vz_bin = np.array([r["vz"][bins == b].mean() for b in range(nbins)])
            vzr_bin = np.array(
                [np.sqrt(np.square(r["vz"][bins == b]).mean()) for b in range(nbins)]
            )
            h_bin = np.array([r["h"][bins == b].mean() for b in range(nbins)]) * 1000
            freq = (
                np.diff(np.unwrap(r["phi"] * 2 * np.pi, axis=0), axis=0).mean()
                / (2 * np.pi)
                / D.env.dt
            )
            print(
                f"\n[{label}] fwd {v}  vz {np.sqrt(np.square(r['vz']).mean()):.3f}  height {r['h'].mean() * 1000:.1f} mm,"
                f" swing p-p {np.ptp(h_bin):.2f} mm | touchdowns {len(tt)}  pre-contact foot vz {pre_v.mean():+.3f} m/s"
                f"  peak Fz {peak.mean():.2f}x wt (p90 {np.percentile(peak, 90):.2f}) | lands at x {land.mean():+.1f} mm"
                f" (stance mean {stance_lx.mean():+.1f}, sd {stance_lx.std():.1f}) | raw df {r['a'][..., 0].mean():+.2f}"
                f" dh {r['a'][..., 1].mean():+.2f}  res rms {np.sqrt(np.square(r['res']).mean()):.2f}  f {freq:.2f} Hz",
                flush=True,
            )
            print("   phase   " + " ".join(f"{(b + 0.5) / nbins:5.2f}" for b in range(nbins)))
            print("   vz mean " + " ".join(f"{x * 100:+5.1f}" for x in vz_bin) + "  (cm/s)")
            print("   vz rms  " + " ".join(f"{x * 100:5.1f}" for x in vzr_bin) + "  (cm/s)")
            print(
                "   h       "
                + " ".join(f"{x - h_bin.mean():+5.1f}" for x in h_bin)
                + "  (mm vs mean)"
            )


def cmd_actions(targets):
    """Raw policy outputs (before the +-1 clip), mean over envs and time:
    df, dh, then x y z per foot. |a| > 1 = parked past the clip."""
    D = nominal(16)
    np.set_printoptions(precision=2, suppress=True, linewidth=200)
    for label, path in expand(targets):
        D = nominal(D.n, path)
        pol = policy(path, D.n, D.env.action_size)
        for name, cmd in (("stand", (0.0, 0.0, 0.0)), ("fwd .3", (0.3, 0.0, 0.0))):
            A = np.stack([np.asarray(a) for _, a, _ in D.run(pol, cmd, 300)]).reshape(
                -1, D.env.action_size
            )
            print(
                f"  {label[:30]:30s} {name:6s} df,dh {A[:, :2].mean(0)}  xyz {FEET} {A[:, 2:].mean(0)}"
                f"  max|a| {np.abs(A).max():.2f}",
                flush=True,
            )


def cmd_rewards(targets):
    """Weighted reward terms (per second) while standing: the policy as is,
    and with its four z offsets zeroed (is the stance it found worth it?)."""
    D = nominal(16)
    w = D.cfg.rewards
    zmask = jp.ones(D.env.action_size).at[jp.array([4, 7, 10, 13])].set(0.0)
    rows = {}
    for label, path in expand(targets):
        D = nominal(D.n, path)
        pol = policy(path, D.n, D.env.action_size)
        for var, mask in (("policy", None), ("z=0", zmask)):
            acc = {}
            for st, _, _ in D.run(pol, (0.0, 0.0, 0.0), 400, act_mask=mask):
                for k, v in st.info["rewards"].items():
                    acc.setdefault(k, []).append(np.asarray(v) * w[k])
            rows[f"{label[:22]} {var}"] = {k: np.mean(v) for k, v in acc.items()}
    keys = [k for k in w if any(abs(r[k]) > 1e-4 for r in rows.values())]
    print(f"{'':30s}" + "".join(f"{k[:11]:>12s}" for k in keys) + f"{'TOTAL':>10s}")
    for name, r in rows.items():
        print(
            f"{name:30s}"
            + "".join(f"{r[k]:12.4f}" for k in keys)
            + f"{sum(r[k] for k in keys if k != 'termination'):10.4f}"
        )


COMMANDS = {
    "stand": cmd_stand,
    "height": cmd_height,
    "bounce": cmd_bounce,
    "actions": cmd_actions,
    "rewards": cmd_rewards,
}


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("command", choices=list(COMMANDS))
    p.add_argument("targets", nargs="+", help="checkpoint .npz, checkpoint folder, or 'zero'")
    args = p.parse_args()
    COMMANDS[args.command](args.targets)


if __name__ == "__main__":
    main()
