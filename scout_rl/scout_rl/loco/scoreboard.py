"""Scoreboard: does a policy walk smoothly and turn exactly as commanded?

    python -m scout_rl.loco.scoreboard --ckpt checkpoints/<run>/ckpt_<steps>.npz [--eval-seed 0]

Prints the reference policy, the candidate, the limit and PASS or FAIL for every line, then
"ALL PASS" or "FAILED: <lines>". The limits, commands and conditions in this file are the goal
that policies are developed against: change the policy, not this file.

Lines 1-6 run 128 robots per command under `v2_conditions` (randomized robots, pushes), except
the "no pushes" wobble (`evaluate --nominal`). Line 7 runs the stress groups with stress.py's
own conditions and robot counts, against the reference. Line 8 times the robot-side runtime on
one CPU core.

Every part runs in its own subprocess (GPU memory) and leaves a JSON file in
logs/scoreboard/<run>_<ckpt>/seed<N>/. The reference's files are reused as long as the
evaluation code is unchanged; the candidate's only with --reuse.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

# set before jax is imported: leaves GPU memory for warp's own buffers (see stress.py)
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np

from scout_rl import constants as C

PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PER_COMMAND = 128
STRESS_PER = 8  # robots per scenario and command, stress.py's default (group C uses 4x)
STRESS_GROUPS = ("A1", "A5", "C")
GPU_PARTS = ("C", "turn", "walk", "nominal", "A1", "A5")  # slowest first
PARALLEL = 3  # parts at once: each compiles on the CPU for half its time, and is small on the GPU

TURN_COMMANDS = [
    (f"turn {wz:+.2f}", [0.0, 0.0, wz], False)
    for w in (0.05, 0.1, 0.2, 0.5)
    for wz in (w, -w)
] + [
    (f"fwd .3 turn {wz:+.1f}", [0.3, 0.0, wz], False) for w in (0.1, 0.4) for wz in (w, -w)
]  # fmt: skip

SPEED_RATIO = (0.97, 1.03)
TURN_RATIO = (0.95, 1.05)
MAX_HEADING_ERROR = 2.0  # deg
MAX_WOBBLE_NOMINAL = 0.10  # rad/s
MAX_WOBBLE_PUSHED = 0.22
MAX_WOBBLE_STANDING = 0.026
MAX_VERTICAL_SPEED = 0.015  # m/s
MAX_FOOT_SLIP = 0.030  # m/s
MAX_JOINT_ACC = 65.0  # rad/s^2
STRESS_EXTRA_FALLS = 1  # robots
STRESS_TRACK_LOSS = 0.02
STRESS_WOBBLE_FACTOR = 1.10
MAX_STEP_MS = 1.0


def fingerprint() -> str:
    """Hash of the code that defines the evaluation, to know when stored results are stale."""
    files = [os.path.join(PACKAGE, "loco", f"{m}.py") for m in ("scoreboard", "evaluate", "stress")]
    sim = os.path.join(PACKAGE, "sim")
    files += sorted(os.path.join(sim, f) for f in os.listdir(sim) if f.endswith(".py"))
    digest = hashlib.sha1()
    for path in files:
        with open(path, "rb") as f:
            digest.update(f.read())
    return digest.hexdigest()


def result_dir(ckpt: str, seed: int) -> str:
    run = os.path.basename(os.path.dirname(os.path.abspath(ckpt)))
    stem = os.path.splitext(os.path.basename(ckpt))[0]
    return os.path.join("logs", "scoreboard", f"{run}_{stem}", f"seed{seed}")


def run_table(ckpt: str, commands: list, seed: int, nominal: bool) -> list[dict]:
    """evaluate.py's rows for `commands` under the walking-bar conditions."""
    from scout_rl.loco.config import LocoConfig, v2_conditions
    from scout_rl.loco.evaluate import config_for, run_commands
    from scout_rl.loco.networks import load_actor

    cfg = LocoConfig() if nominal else v2_conditions(LocoConfig())
    if nominal:
        cfg = replace(cfg, sim=replace(cfg.sim, randomize=False, pushes=False))
    return run_commands(config_for(ckpt, cfg), PER_COMMAND, load_actor(ckpt), commands, seed)[0]


def run_stress(ckpt: str, group: str, seed: int) -> list[dict]:
    """stress.py's per-scenario summary, with the number of robots that fell."""
    from scout_rl.loco import stress
    from scout_rl.loco.networks import load_actor

    res = stress.run_policies(group, ckpt, STRESS_PER, {"policy": load_actor(ckpt)}, seed=seed)
    n = 4 * STRESS_PER if group == "C" else len(stress.GROUPS[group]["cmds"]) * STRESS_PER
    return [{**s, "fallen": round(s["fall"] / 100 * n)} for s in res["policy"]["summary"]]


def time_runtime(ckpt: str, steps: int = 2000) -> dict:
    """Wall time of one robot-side control step (observation to joint targets), in ms."""
    from scout_rl.loco.runtime import Runtime

    rng = np.random.default_rng(0)
    gyro, grav = 0.1 * rng.standard_normal((steps, 3)), np.tile([0.0, 0.0, -1.0], (steps, 1))
    rt = Runtime(ckpt)
    rt.reset(gyro[0], grav[0], 0.0)
    ms = []
    for i in range(steps):
        start = time.perf_counter()
        rt.step(gyro[i], grav[i], 0.0, [0.3, 0.0, 0.1], True)
        ms.append(1e3 * (time.perf_counter() - start))
    ms = np.array(ms[steps // 10 :])  # without the compilation
    return {"median": float(np.median(ms)), "p95": float(np.percentile(ms, 95))}


def run_part(ckpt: str, part: str, seed: int):
    from scout_rl.loco.evaluate import COMMANDS

    if part == "cpu":
        return time_runtime(ckpt)
    if part in STRESS_GROUPS:
        return run_stress(ckpt, part, seed)
    return run_table(ckpt, TURN_COMMANDS if part == "turn" else COMMANDS, seed, part == "nominal")


def part_env(part: str) -> dict:
    """Environment of a part's subprocess: the CPU timing gets one core and no GPU."""
    env = dict(os.environ)
    if part == "cpu":
        env.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
        env["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
    return env


def measure(ckpt: str, seed: int, reuse: bool) -> dict:
    """{part: result} of a checkpoint, running the parts that have no current file."""
    out_dir = result_dir(ckpt, seed)
    os.makedirs(out_dir, exist_ok=True)
    code = fingerprint()

    def result(part: str):
        path = os.path.join(out_dir, f"{part}.json")
        if reuse and os.path.exists(path):
            with open(path) as f:
                stored = json.load(f)
            if stored["code"] == code:
                return stored["result"]
        cmd = [sys.executable, "-m", "scout_rl.loco.scoreboard", "--ckpt", ckpt]
        cmd += ["--eval-seed", str(seed), "--_part", part, "--_out", path]
        run = subprocess.run(cmd, env=part_env(part), stderr=subprocess.PIPE, text=True)
        if run.returncode != 0:
            raise RuntimeError(f"part {part} of {ckpt} failed:\n{run.stderr}")
        with open(path) as f:
            return json.load(f)["result"]

    with ThreadPoolExecutor(PARALLEL) as pool:
        results = dict(zip(GPU_PARTS, pool.map(result, GPU_PARTS), strict=True))
    results["cpu"] = result("cpu")  # alone, so that nothing else slows it down
    return results


class Board:
    """Collects the lines and what failed."""

    def __init__(self):
        self.failed: list[str] = []

    def section(self, title: str):
        print(f"\n{title}")
        print(f"  {'':24s} {'reference':>10s} {'candidate':>10s}  {'limit':16s}")

    def line(self, key: str, name: str, ref, cand, limit: str, ok: bool, fmt: str = "{:.3f}"):
        """One comparison; a NaN candidate value (every robot fell) never passes."""
        ok = bool(ok) and math.isfinite(cand)
        shown = [fmt.format(v) if math.isfinite(v) else "-" for v in (ref, cand)]
        verdict = "PASS" if ok else "FAIL"
        print(f"  {name:24s} {shown[0]:>10s} {shown[1]:>10s}  {limit:16s} {verdict}")
        if not ok:
            self.failed.append(f"{key} {name}")

    def at_most(self, key: str, name: str, ref, cand, limit: float, fmt: str = "{:.3f}"):
        self.line(key, name, ref, cand, f"<= {fmt.format(limit)}", cand <= limit, fmt)

    def between(self, key: str, name: str, ref, cand, limits: tuple):
        lo, hi = limits
        self.line(key, name, ref, cand, f"{lo:.2f} - {hi:.2f}", lo <= cand <= hi)


def walk_mean(rows: list[dict], key: str) -> float:
    return float(np.mean([r[key] for r in rows if r["cmd"] != "stand"]))


def report(ref: dict, cand: dict) -> list[str]:
    """Print every line; returns the failed ones."""
    board = Board()

    board.section("1. Falls, % of robots")
    for table in ("walk", "turn"):
        for r, c in zip(ref[table], cand[table], strict=True):
            board.at_most("1", c["cmd"], r["fall"], c["fall"], 0.0, "{:.1f}")

    board.section("2. Speed achieved / commanded")
    for r, c in zip(ref["walk"], cand["walk"], strict=True):
        if c["cmd"] != "stand":
            board.between("2", c["cmd"], r["track"], c["track"], SPEED_RATIO)

    board.section("3. Yaw rate achieved / commanded")
    for r, c, (_, cmd, _) in zip(ref["turn"], cand["turn"], TURN_COMMANDS, strict=True):
        board.between("3", c["cmd"], r["wz"] / cmd[2], c["wz"] / cmd[2], TURN_RATIO)

    board.section("4. Heading error after 10 s, deg")
    held = [(r, c) for r, c in zip(ref["walk"], cand["walk"], strict=True) if "hdg" in c["cmd"]]
    for r, c in held + list(zip(ref["turn"], cand["turn"], strict=True)):
        board.at_most("4", c["cmd"], r["yaw_err"], c["yaw_err"], MAX_HEADING_ERROR, "{:.2f}")

    board.section("5. Wobble: roll-pitch rate, rad/s")
    for name, table, limit in (
        ("walking, no pushes", "nominal", MAX_WOBBLE_NOMINAL),
        ("walking, pushed", "walk", MAX_WOBBLE_PUSHED),
    ):
        board.at_most("5", name, *(walk_mean(p[table], "rp") for p in (ref, cand)), limit)
    stand = [next(r for r in p["walk"] if r["cmd"] == "stand")["rp"] for p in (ref, cand)]
    board.at_most("5", "standing, pushed", *stand, MAX_WOBBLE_STANDING, "{:.4f}")

    board.section("6. Smoothness, mean of the walking commands")
    for name, key, limit, fmt in (
        ("vertical speed, m/s", "vz", MAX_VERTICAL_SPEED, "{:.4f}"),
        ("foot slip, m/s", "slip", MAX_FOOT_SLIP, "{:.4f}"),
        ("joint acceleration", "qacc", MAX_JOINT_ACC, "{:.1f}"),
    ):
        board.at_most("6", name, *(walk_mean(p["walk"], key) for p in (ref, cand)), limit, fmt)

    for group in STRESS_GROUPS:
        board.section(f"7. Stress {group}: robots fallen, tracking, wobble")
        for r, c in zip(ref[group], cand[group], strict=True):
            name = c["scenario"]
            limit = r["fallen"] + STRESS_EXTRA_FALLS
            board.at_most("7", f"{name}: falls", r["fallen"], c["fallen"], limit, "{:.0f}")
            if math.isfinite(r["track"]):  # changing commands have no tracking ratio
                # a reference that overshoots must not fail a candidate that is exact
                least, got = min(r["track"], 1.0) - STRESS_TRACK_LOSS, c["track"]
                board.line("7", f"{name}: track", r["track"], got, f">= {least:.3f}", got >= least)
            most = r["rp"] * STRESS_WOBBLE_FACTOR
            board.at_most("7", f"{name}: wobble", r["rp"], c["rp"], most)

    board.section("8. Control step on one CPU core, ms")
    board.at_most("8", "median", ref["cpu"]["median"], cand["cpu"]["median"], MAX_STEP_MS)
    return board.failed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--eval-seed", type=int, default=0)
    p.add_argument("--reuse", action="store_true", help="use the candidate's stored results too")
    p.add_argument("--_part", default="", help=argparse.SUPPRESS)
    p.add_argument("--_out", default="", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args._part:
        if args._part == "cpu":
            os.sched_setaffinity(0, {sorted(os.sched_getaffinity(0))[-1]})
        result = run_part(args.ckpt, args._part, args.eval_seed)
        with open(args._out, "w") as f:
            json.dump({"code": fingerprint(), "result": result}, f, indent=1, default=float)
        return

    reference = os.path.relpath(C.resolve_ckpt(None))
    ref = measure(reference, args.eval_seed, reuse=True)
    cand = measure(args.ckpt, args.eval_seed, args.reuse)
    print(f"SCOREBOARD {args.ckpt}, evaluation seed {args.eval_seed}, reference {reference}")
    failed = report(ref, cand)
    print("\n" + (f"FAILED: {'; '.join(failed)}" if failed else "ALL PASS"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
