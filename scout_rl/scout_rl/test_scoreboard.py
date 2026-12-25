"""Checks of the scoreboard and of what the evaluator needs for it.

    python -m scout_rl.test_scoreboard

The report is checked on made-up results; the last check runs the simulator (GPU).
"""

import contextlib
import copy
import io
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import warp as wp

wp.config.log_level = wp.LOG_WARNING
wp.init()
import jax.numpy as jp

from scout_rl.loco import scoreboard as sb
from scout_rl.loco.evaluate import COMMANDS


def made_up_results() -> dict:
    """A policy that meets every limit."""
    good = {"fall": 0.0, "track": 1.0, "yaw_err": 1.0, "rp": 0.02, "vz": 0.01}
    good |= {"slip": 0.02, "qacc": 50.0}
    walk = [{**good, "cmd": label} for label, _, _ in COMMANDS]
    turn = [{**good, "cmd": label, "wz": cmd[2]} for label, cmd, _ in sb.TURN_COMMANDS]
    stress = [{"scenario": "nominal", "fallen": 0, "track": 1.02, "rp": 0.2}]
    stress += [{"scenario": "schedule", "fallen": 3, "track": float("nan"), "rp": 0.4}]
    groups = {group: copy.deepcopy(stress) for group in sb.STRESS_GROUPS}
    return {"walk": walk, "nominal": walk, "turn": turn, **groups, "cpu": {"median": 0.5}}


def failures(ref: dict, cand: dict) -> list[str]:
    with contextlib.redirect_stdout(io.StringIO()):
        return sb.report(ref, cand)


def check_report():
    ref = made_up_results()
    assert failures(ref, ref) == []

    exact = copy.deepcopy(ref)
    exact["C"][0]["track"] = 1.0  # the reference overshoots
    assert failures(ref, exact) == []

    cases = [
        ("walk", 1, {"fall": 0.8}, "1 fwd .3"),
        ("walk", 6, {"track": 0.96}, "2 back .3"),
        ("turn", 1, {"wz": -0.047}, "3 turn -0.05"),
        ("turn", 7, {"yaw_err": 2.1}, "4 turn -0.50"),
        ("walk", 0, {"rp": 0.027}, "5 standing, pushed"),
        ("A1", 0, {"fallen": 2}, "7 nominal: falls"),
        ("A5", 0, {"track": 0.97}, "7 nominal: track"),
        ("C", 1, {"rp": 0.45}, "7 schedule: wobble"),
        ("C", 0, {"rp": float("nan"), "track": float("nan")}, "7 nominal: wobble"),
    ]
    for part, row, change, line in cases:
        cand = copy.deepcopy(ref)
        cand[part][row].update(change)
        assert line in failures(ref, cand), (line, failures(ref, cand))

    slow = {**ref, "cpu": {"median": 1.1}}
    assert failures(ref, slow) == ["8 median"]
    print("report check ok: a perfect policy passes, each kind of line can fail, NaN fails")


class Remembering:
    """The reference policy, wrapped so that it needs its carry: the carry holds the
    observation it acts on, and `ended` must arrive with the right shape."""

    def __init__(self, policy):
        self.policy = policy

    def init_carry(self, n):
        return {"steps": jp.zeros(n, jp.int32)}

    def __call__(self, obs, carry, ended):
        steps = jp.where(ended, 0, carry["steps"]) + 1
        return self.policy(obs) * (steps > 0)[:, None], {"steps": steps}


def check_rollout():
    """A policy with state runs, and the heading error is the integral of the command."""
    from scout_rl import constants as C
    from scout_rl.loco.config import LocoConfig
    from scout_rl.loco.env import LocoEnv
    from scout_rl.loco.evaluate import config_for, rollout
    from scout_rl.loco.networks import load_actor

    ckpt = C.resolve_ckpt(None)
    n, seconds = 16, 4.0
    env = LocoEnv(config_for(ckpt, LocoConfig()), n)
    cmds = np.tile(np.float32([0.2, 0.0, 0.4]), (n, 1))
    kw = dict(seconds=seconds, window_s=0.02)
    policy = load_actor(ckpt)
    plain = rollout(env, policy, lambda t: cmds, np.zeros(n, bool), **kw)
    carried = rollout(env, Remembering(policy), lambda t: cmds, np.zeros(n, bool), **kw)
    assert np.allclose(plain["vx"], carried["vx"], atol=0.03)

    ok = ~plain["fallen"]
    turned = np.degrees(plain["wz"] * seconds)
    short = np.degrees(0.4 * (seconds - env.dt)) - turned
    assert np.abs(plain["yaw_err"] - np.abs(short))[ok].max() < 2.0, (plain["yaw_err"], short)
    print("rollout check ok: policies with state, heading error against the integrated command")


if __name__ == "__main__":
    check_report()
    check_rollout()
    print("\nall scoreboard checks passed")
