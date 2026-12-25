"""Checks for the learned world model (scout_rl/wm).

    python -m scout_rl.test_wm

CPU checks always run; the simulator checks need a GPU visible to JAX.
"""

import warp as wp

wp.config.log_level = wp.LOG_WARNING  # no init banner or per-module "load ... took X ms" lines
wp.init()
import jax
import jax.numpy as jp
import mujoco
import numpy as np

from scout_rl import constants as C
from scout_rl.loco import kinematics as kin
from scout_rl.wm import model as wm
from scout_rl.wm import state as ws


def check_state_matches_mujoco():
    # tilted, moving, random joints: the state and foot heights against MuJoCo's own
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    d = mujoco.MjData(m)
    geo = kin.geometry_from_model(m)
    rng = np.random.default_rng(0)
    imu = m.site("imu").id
    err = 0.0
    for _ in range(50):
        d.qpos[:] = m.key_qpos[0]
        d.qpos[2] = rng.uniform(0.1, 0.3)
        quat = np.array([1.0, *rng.uniform(-0.5, 0.5, 3)])
        d.qpos[3:7] = quat / np.linalg.norm(quat)
        d.qpos[7:] += rng.uniform(-0.3, 0.3, 12)
        d.qvel[:] = rng.uniform(-1.0, 1.0, m.nv)
        mujoco.mj_forward(m, d)
        s = np.asarray(ws.robot_state(jp.array(d.qpos), jp.array(d.qvel)))
        rot = d.site_xmat[imu].reshape(3, 3)
        gyro = d.sensordata[m.sensor_adr[m.sensor(C.GYRO_SENSOR).id] :][:3]
        linvel = d.sensordata[m.sensor_adr[m.sensor(C.LINVEL_SENSOR).id] :][:3]
        feet_z = np.array([d.site_xpos[m.site(n).id][2] for n in C.FOOT_SITES])
        err = max(
            err,
            np.abs(s[ws.GRAVITY] + rot[2]).max(),
            np.abs(s[ws.LINVEL] - rot.T @ linvel).max(),
            np.abs(s[ws.ANGVEL] - gyro).max(),
            np.abs(np.asarray(ws.foot_clearance(jp.array(s), geo)) - feet_z).max(),
        )
    assert err < 1e-5, err
    print(f"state check ok: gravity, velocities and foot heights match MuJoCo, max err {err:.1e}")


def check_applied_targets():
    # against the simulator's own buffer arithmetic (push, then read `delay` back)
    from scout_rl.sim import servo

    n_sub, size = 10, 44
    issued = jp.arange(200.0)[:, None] * jp.ones(12)
    for delay in (n_sub, 33, 43):
        buf = servo.init_target_buffer(issued[0], size - 1)
        for t in issued[1:100]:
            buf = servo.push_target(buf, t)
        ours = ws.applied_targets(buf, jp.array(delay), n_sub)
        seen = []
        for t in issued[100 : 100 + n_sub]:
            buf = servo.push_target(buf, t)
            seen.append(servo.delayed_target(buf, jp.array(delay)))
        assert np.array_equal(ours, jp.stack(seen)), delay
    print("applied-target check ok: same targets as the simulator's delay line (20-86 ms)")


def _random_steps(rng, time, batch):
    """Made-up but valid periods: near the stand pose, no episode ends."""
    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    stand = np.zeros(ws.STATE_SIZE)
    stand[ws.GRAVITY] = [0.0, 0.0, -1.0]
    stand[ws.HEIGHT] = m.key_qpos[0, 2]
    stand[ws.JOINT_POS] = m.key_qpos[0, C.QPOS_JOINT_START :]
    lead = (time, batch)
    q = stand[ws.JOINT_POS]
    steps = wm.Steps(
        state=stand + rng.normal(0.0, 0.05, (*lead, ws.STATE_SIZE)),
        kick=rng.normal(0.0, 0.1, (*lead, 3)),
        applied=q + rng.normal(0.0, 0.1, (*lead, 3, 12)),
        domain=rng.normal(1.0, 0.1, (*lead, ws.DOMAIN_SIZE)),
        contact=rng.integers(0, 2, (*lead, 4)),
        joint_acc=rng.uniform(1e3, 1e5, lead),
        end=np.zeros(lead, bool),
        order=np.zeros((*lead, 5)),
    )
    steps = jax.tree_util.tree_map(lambda x: jp.asarray(x, jp.float32), steps)
    return steps._replace(end=steps.end.astype(bool)), kin.geometry_from_model(m)


def check_model_window():
    # the model sees a window's first state only, and nothing past an episode's end counts
    steps, geo = _random_steps(np.random.default_rng(0), 9, 16)
    cfg = wm.ModelConfig(hidden=(32, 32))
    params = wm.init(jax.random.PRNGKey(0), cfg, steps, geo)
    inputs = jax.tree_util.tree_map(lambda x: x[:-1], steps)
    out = wm.imagine_batch(params, steps.state[0], inputs, geo)
    blind = inputs._replace(state=jp.full_like(inputs.state, jp.nan))
    again = wm.imagine_batch(params, steps.state[0], blind, geo)
    assert np.array_equal(out.state, again.state), "imagination read the recorded states"

    ended = steps._replace(end=steps.end.at[3].set(True))
    broken = ended._replace(state=ended.state.at[4:].add(100.0))
    a, b = (wm.loss(params, cfg, w, geo)[0] for w in (ended, broken))
    assert np.isfinite(a) and a == b, "states of the next episode entered the loss"
    print("model window check ok: imagines from the first state, stops at episode ends")


def check_windows_are_consecutive():
    # tag every period with its time and env: a window must stay in one env, step by step
    from scout_rl.wm import fit

    steps, _ = _random_steps(np.random.default_rng(0), 60, 7)
    tag = jp.arange(60)[:, None] * 100 + jp.arange(7)
    steps = steps._replace(joint_acc=tag)
    windows = {
        "random": fit.sample_windows(jax.random.PRNGKey(0), steps, 9, 5000).joint_acc,
        "held-out": fit.held_out_windows(steps).joint_acc,
    }
    for name, w in windows.items():
        assert (jp.diff(w, axis=0) == 100).all(), name
    assert set(np.unique(windows["random"])) == set(np.unique(tag)), "some periods never drawn"

    # the same periods as a ring whose newest entry sits just before its oldest
    ring = jax.tree_util.tree_map(lambda x: jp.roll(x, 23, axis=0), steps)
    w = fit.sample_windows(jax.random.PRNGKey(0), ring, 9, 5000, oldest=23).joint_acc
    assert np.array_equal(w, windows["random"]), "a window crossed the end of the ring"
    print("window sampling check ok: consecutive periods of one env, all of them reachable")


def gpu_available() -> bool:
    return jax.default_backend() == "gpu"


def check_recorded_targets_make_the_torque():
    # recorded targets + servo law must give the simulator's torque: a wrong delay,
    # offset or substep would not
    from scout_rl.loco.config import LocoConfig
    from scout_rl.sim import domain as dom_fn
    from scout_rl.sim import servo
    from scout_rl.wm import collect

    n, cfg = 16, LocoConfig()
    env = collect.make_env(cfg, n)

    def torque(rec, state):
        kp, stall, _ = dom_fn.servo_params(state.sim.domain, cfg.sim)
        # MuJoCo moves the joints with the new velocity, so this undoes the last substep
        nxt = ws.robot_state(state.sim.data.qpos, state.sim.data.qvel)
        q = nxt[ws.JOINT_POS] - cfg.sim.physics_dt * nxt[ws.JOINT_VEL]
        lo, hi = env.sim.joint_lower, env.sim.joint_upper
        deadband = state.sim.domain["deadband"]
        return servo.servo_torque(rec["applied"][-1], q, kp, stall, deadband, 0.0, lo, hi)

    @jax.jit
    def period(state, key):
        rec = jax.vmap(lambda s: collect.observe(env, s))(state)
        action = jax.random.uniform(key, (n, env.action_size), minval=-1.0, maxval=1.0)
        state = jax.vmap(env.step)(state, action)
        return state, jax.vmap(torque)(rec, state), state.done | state.truncation

    state = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), n))
    err = largest = 0.0
    for key in jax.random.split(jax.random.PRNGKey(1), 60):
        state, tau, end = period(state, key)
        going = ~np.asarray(end)
        real = np.asarray(state.sim.torque)[going]
        err = max(err, np.abs(np.asarray(tau)[going] - real).max())
        largest = max(largest, np.abs(real).max())
    assert largest > 1.0 and err < 0.02, (largest, err)
    print(f"recorded-target check ok: torque error {err:.4f} of up to {largest:.2f} N*m")


def _noise_free_env(n, resample_s, steer=False):
    """Dreams and the simulator draw different sensor noise, so comparing them needs none."""
    from dataclasses import replace

    from scout_rl.loco.config import LocoConfig
    from scout_rl.loco.steering import SteerConfig
    from scout_rl.wm import collect
    from scout_rl.wm.dream import DreamEnv

    cfg = LocoConfig()
    quiet = {"compass_noise_range": (0.0, 0.0), "compass_wander_range": (0.0, 0.0)}
    domain = replace(cfg.sim.domain, compass_jump_rate_range=(0.0, 0.0), **quiet)
    imu = replace(cfg.sim.imu, gyro_noise=0.0, gravity_noise=0.0)
    cmd = replace(cfg.cmd, resample_s=resample_s)
    cfg = replace(cfg, cmd=cmd, sim=replace(cfg.sim, domain=domain, imu=imu))
    # the terms that are off by default too
    rewards = {**cfg.rewards, "mean_speed": 1.0, "foot_scuff": -1.0, "stand_wobble": -1.0}
    cfg = replace(cfg, steer=SteerConfig(enabled=steer), rewards=rewards)
    env = collect.make_env(cfg, n)
    return cfg, env, DreamEnv(env, cfg)


def check_dream_matches_env():
    # given the simulator's own physics, a dream must give LocoEnv's observations and rewards
    n = 32
    cfg, env, dream_env = _noise_free_env(n, resample_s=(100.0, 100.0))

    @jax.jit
    def period(state, dream, key):
        action = 0.4 * jax.random.normal(key, (n, env.action_size))
        keys = jax.random.split(key, n)
        _, plan = jax.vmap(dream_env.before)(dream, action, keys)
        state = jax.vmap(env.step)(state, action)
        data = state.sim.data
        dream, out = jax.vmap(dream_env.after)(
            dream,
            plan,
            jax.vmap(ws.robot_state)(data.qpos, data.qvel),
            jax.vmap(env.sim.privileged)(state.sim)["foot_contact"],
            jp.sum(state.sim.qacc_sq, axis=-1),
            keys,
        )
        w, dt = cfg.rewards, env.dt
        gap = {k: jp.abs(v - state.info["rewards"][k]) * abs(w[k]) for k, v in out.terms.items()}
        gap["total"] = jp.abs(out.reward - state.reward) / dt
        real = jax.vmap(dream_env.start)(state)
        now, real_now = dream.info["hist"][:, -1], real.info["hist"][:, -1]
        obs = {
            "exact": jp.maximum(
                jp.abs(now - real_now)[:, 6:].max(axis=1),
                jp.abs(dream.target_buf - real.target_buf).max(axis=(1, 2)),
            ),
            "yaw": jp.abs(jp.sin(dream.yaw - real.yaw)),
            "gyro": jp.square(now - real_now)[:, :3].mean(axis=1),
            "gyro signal": jp.square(real_now)[:, :3].mean(axis=1),
            "gravity": jp.square(now - real_now)[:, 3:6].mean(axis=1),
        }
        # yaw is integrated from 50 Hz rates and steers the heading hold; start each
        # period from the true one so its drift does not hide in everything else
        dream = dream._replace(yaw=real.yaw)
        return state, dream, gap, obs, state.done | state.truncation | (out.fell > 0)

    state = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), n))
    dream = jax.vmap(dream_env.start)(state)
    going, gaps, sizes = np.ones(n, bool), [], []
    for key in jax.random.split(jax.random.PRNGKey(1), 100):
        state, dream, gap, obs, end = period(state, dream, key)
        going &= ~np.asarray(end)
        gaps.append({k: np.asarray(v)[going].mean() for k, v in gap.items()})
        sizes.append({k: np.asarray(v)[going] for k, v in obs.items()})
    assert going.sum() > n // 2, "too many falls to compare anything"
    size = {k: np.concatenate([d[k] for d in sizes]) for k in sizes[0]}
    gyro = np.sqrt(size["gyro"].mean() / size["gyro signal"].mean())
    gravity = np.sqrt(size["gravity"].mean())
    reward = {k: float(np.mean([g[k] for g in gaps])) for k in gaps[0]}
    assert size["exact"].max() < 1e-5, size["exact"].max()
    assert size["yaw"].max() < 0.02 and gyro < 0.3 and gravity < 0.005, (gyro, gravity)
    assert reward["total"] < 0.1, reward
    print(
        f"dream check ok: commands and targets exact, gyro within {100 * gyro:.0f}% and gravity "
        f"within {gravity:.4f} RMS, reward within {reward['total']:.3f} per s"
    )


def check_corrected_dream_repeats_simulation():
    # with the recorded actions, corrections make even an untrained model repeat what the
    # simulator did, through pushes, new commands and other robots' resets
    from scout_rl.wm import collect

    n, horizon = 64, 40
    cfg, env, dream_env = _noise_free_env(n, resample_s=(0.1, 0.8), steer=True)

    def simulate(state, key):
        k_act, k_kick, k_do = jax.random.split(key, 3)
        action = 0.4 * jax.random.normal(k_act, (n, env.action_size))
        kick = jax.random.uniform(k_kick, (n, 2), minval=-0.3, maxval=0.3)
        kick *= jax.random.bernoulli(k_do, 0.1, (n, 1))
        state, record = collect.period(env, state, action, kick)
        return state, (record, action, state.reward)

    state = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), n))
    keys = jax.random.split(jax.random.PRNGKey(1), 2 * horizon + 1)
    state, _ = jax.lax.scan(simulate, state, keys[:horizon])
    start = jax.vmap(dream_env.start)(state)
    _, (recorded, actions, reward) = jax.lax.scan(simulate, state, keys[horizon:])
    model = wm.init(jax.random.PRNGKey(0), wm.ModelConfig(hidden=(32,)), recorded, env.ctrl.geo)

    def replay(start, recorded, actions, key):
        fix = wm.corrections(model, recorded, env.ctrl.geo)
        valid = jp.append(1.0, wm.same_episode(recorded)[:-1]) > 0
        periods = jax.tree_util.tree_map(lambda x: x[:-1], recorded)

        def one(dream, x):
            dream, out = dream_env.step(model, dream, *x)
            return dream, (dream.state, out)

        xs = (actions[:-1], periods, fix, valid, jax.random.split(key, horizon))
        return jax.lax.scan(one, start, xs)[1]

    states, out = jax.jit(jax.vmap(replay, (0, 1, 1, 0), 1))(
        start, recorded, actions, jax.random.split(jax.random.PRNGKey(2), n)
    )
    # the collector lets robots go on past the fall limit, where a dream counts a fall
    whole = np.asarray((wm.same_episode(recorded)[-1] > 0) & (out.fell.sum(axis=0) == 0))
    changes = int((jp.abs(jp.diff(recorded.order[:, :, :3], axis=0)).sum(-1) > 0).sum())
    assert whole.sum() > n // 2 and changes > n, (whole.sum(), changes)
    state_gap = np.abs(np.asarray(states - recorded.state[1:]))[:, whole].max()
    reward_gap = np.abs(np.asarray(out.reward - reward[:-1]))[:, whole].mean() / env.dt
    assert state_gap < 0.02 and reward_gap < 0.1, (state_gap, reward_gap)
    print(
        f"corrected dream check ok: an untrained model repeats {horizon} simulated periods with "
        f"{changes} command changes, state gap {state_gap:.1e}, reward gap {reward_gap:.3f} per s"
    )


def check_worse_robots():
    """Only the rough half of the training robots gets larger calibration errors, each up to
    its own multiple of the range, and a wider range of delays, and again after every new
    episode."""
    from dataclasses import replace

    from scout_rl.loco import networks as nets
    from scout_rl.loco.config import LocoConfig, PPOConfig
    from scout_rl.loco.controller import ACTION_SIZE, OBS_SIZE
    from scout_rl.loco.env import EST_SIZE
    from scout_rl.wm.train import TrainConfig, Trainer

    cfg, n = replace(LocoConfig(), episode_s=0.1), 32  # every episode ends within `simulate`
    obs_size = OBS_SIZE * cfg.history
    params = nets.init_params(
        jax.random.PRNGKey(0), obs_size, 1, ACTION_SIZE, EST_SIZE, PPOConfig()
    )
    norm = {"actor": nets.norm_init(obs_size)}
    tc = TrainConfig(n_envs=n, offset_scale=3.0, shortest_delay=0.03, longest_delay=0.11)
    trainer = Trainer(cfg, tc, params, norm)
    state = jax.jit(jax.vmap(trainer.env.reset))(jax.random.split(jax.random.PRNGKey(0), n))
    state, data, _ = jax.jit(trainer.simulate)(params, state, jax.random.PRNGKey(1))
    assert data.end.any(axis=0).all()
    size = jp.abs(state.sim.domain["joint_offset"]).max(axis=1) / cfg.sim.domain.joint_offset_range
    assert (size <= trainer.offset_scale + 1e-5).all(), size / trainer.offset_scale
    ordinary, rough = float(size[: n // 2].max()), float(size[n // 2 :].max())
    assert ordinary <= 1.0 + 1e-5 and rough > 2.0, (ordinary, rough)
    delay = np.asarray(state.sim.domain["action_delay"]) * cfg.sim.physics_dt
    halves = [(1e3 * d.min(), 1e3 * d.max()) for d in (delay[: n // 2], delay[n // 2 :])]
    (low, high), (short, long) = halves
    assert low > 65 and high < 87 and 29 < short < 45 and 95 < long < 111, halves
    print(
        f"worse robots ok: calibration errors up to {rough:.1f} ranges and delays of "
        f"{short:.0f}-{long:.0f} ms in the rough half, {ordinary:.1f} and "
        f"{low:.0f}-{high:.0f} ms in the ordinary one"
    )


def main():
    check_state_matches_mujoco()
    check_applied_targets()
    check_model_window()
    check_windows_are_consecutive()
    if not gpu_available():
        print("\nno GPU visible to JAX: skipping the simulator checks")
        return
    check_recorded_targets_make_the_torque()
    check_dream_matches_env()
    check_corrected_dream_repeats_simulation()
    check_worse_robots()
    print("\nall world-model checks passed")


if __name__ == "__main__":
    main()
