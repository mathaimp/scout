"""Phase-2 locomotion config: gait generator, commands, rewards, PPO."""

import json
import os
import warnings
from dataclasses import dataclass, field, fields, replace

from scout_rl.loco.steering import SteerConfig
from scout_rl.sim.config import SimConfig


@dataclass(frozen=True)
class GaitConfig:
    """Trot trajectory generator (foot space, base frame).

    Stance feet move at exactly the commanded body velocity (rigid-body
    v + w x r per foot); swing is a C1 quintic in xy and a C2 bump in z.
    """

    # walking trot: duty 0.6 overlaps diagonal pairs (brief 4-foot support), which
    # keeps the feet on the ground and cuts roll-pitch rate and slip (docs/05_phase2_loco.md).
    # cadence rises with speed so stride length stays within reach of
    # weak servos on low friction: f = f0 + f_gain * speed (+ policy df)
    f0: float = 1.8  # Hz at zero speed
    f_gain: float = 1.0  # Hz per m/s of foot speed (2.4 Hz at 0.6 m/s)
    df_max: float = 0.5  # Hz, policy frequency authority
    duty: float = 0.6  # stance fraction (walking trot)
    offsets: tuple = (0.0, 0.5, 0.5, 0.0)  # FL FR BL BR phase offsets
    # m, the stance relative to the stand keyframe, walking and standing: body higher, each
    # foot further out along x and y. Straighter legs swing through a smaller angle, so the
    # round feet roll less over the ground; a larger footprint rocks less when pushed
    taller: float = 0.0
    longer: float = 0.0
    wider: float = 0.0
    h0: float = 0.035  # m, nominal swing apex
    # swing curves of lower degree: less joint acceleration for the same step, but it jumps
    # at lift-off and touch-down
    gentle_swing: bool = False
    # step up early and come down slowly: at speed, most of the wobble that is left is the
    # shock of the feet landing
    soft_landing: bool = False
    # and stop moving over the ground early in the descent: feet land a little before the
    # plan, and with the other curves they are still travelling then and slide
    still_landing: bool = False
    dh_frac: float = 0.5  # policy step-height authority down (h >= 0.5 h0 = 1.75 cm)
    # ... and up (h <= 2 h0 = 7 cm, for rough terrain); the nominal step stays
    # 3.5 cm: a taller nominal step makes the bare generator sway, bounce and slip
    # more on flat ground
    dh_up: float = 1.0
    res_scale: tuple = (0.03, 0.03, 0.02)  # m, per-foot xyz residual authority
    stand_res_frac: float = 0.2  # fraction of res_scale at zero command (+-6 / 6 / 4 mm)
    action_tau: float = 0.03  # s, first-order filter on policy outputs
    # gait activation: feet only lift when a command asks for motion;
    # ramps smoothly so starting/stopping never steps the targets
    act_on: float = 0.05  # command magnitude where activation is full
    act_rate: float = 4.0  # 1/s, activation ramp rate
    # m per rad: |wz| counts as this much speed in the activation (and the reward's
    # "moving" flag); the foot radius (0.15) left slow turns in place barely stepping
    act_wz_weight: float = 1.0


@dataclass(frozen=True)
class CommandConfig:
    vx_range: tuple = (-0.4, 0.6)  # m/s
    vy_range: tuple = (-0.3, 0.3)  # m/s
    wz_range: tuple = (-0.8, 0.8)  # rad/s
    resample_s: tuple = (4.0, 10.0)  # random interval between resamples
    p_zero: float = 0.1  # stand still
    p_straight: float = 0.2  # pure forward/backward (vy = wz = 0)
    # heading hold (loco/heading.py) on the BNO055 compass yaw; its small slow wz is
    # also covered by free-mode wz commands, so it needs only a modest share.
    p_heading: float = 0.3
    p_turn: float = 0.1  # turn in place (vx = vy = 0); the rest is free (all three random)
    turn_wz: tuple = (0.03, 0.8)  # rad/s, |wz| log-uniform in turn mode, so slow turns are common
    heading_kp: float = 1.0  # rad/s per rad of heading error
    heading_wz_max: float = 0.3  # rad/s, correction cap (gentle, never sharp)
    heading_deadband: float = 0.035  # rad (2°), ignore smaller errors
    heading_jump: float = 0.1  # rad, one-step compass jump -> re-latch
    heading_offset: float = 0.2  # rad, initial error after latching (disturbance)
    # rate limits on the command the gait/policy see (joystick shaping,
    # identical on the robot). Slower ramps (0.5 / 1.0) reduce stop-go and
    # twitchy-stick wobble but are a deploy-time choice: training stays at these
    # values (docs/06_stress.md, stress group C_ramp0.5)
    ramp_v: float = 1.0  # m/s^2
    ramp_wz: float = 2.0  # rad/s^2


# reward weights (per second; multiplied by control_dt in the env)
DEFAULT_REWARDS = {
    "track_lin": 1.5,
    "track_ang": 0.8,
    # error of the velocity averaged over about a stride: the terms above hardly feel a
    # steady 5%, and they also punish the harmless swaying within a stride
    "mean_speed": 0.0,
    "lin_vel_z": -20.0,  # strong enough to matter at the 0.03 m/s trot dip
    "ang_vel_xy": -0.05,
    "orientation": -5.0,
    "base_height": -50.0,
    "torques": -2e-4,
    "joint_acc": -2.5e-7,
    "action_rate": -0.02,
    "action_acc": -0.01,
    "residual": -0.05,
    "feet_slip": -0.1,
    # speed of the feet close to the ground, in contact or not: without it, a policy that
    # is to wobble less swings its feet so low that calibration errors make them scrape
    "foot_scuff": 0.0,
    "joint_limits": -2.0,
    "stand_still": -0.5,
    "stand_contact": -0.5,  # per foot out of contact, zero command (~20% of the standing reward)
    "stand_height": -20.0,  # per metre of height error, zero command (12 mm -> 0.24/s)
    "stand_wobble": 0.0,  # roll-pitch rate at zero command, where it is far smaller
    "termination": -2.0,
}


@dataclass(frozen=True)
class CurriculumConfig:
    """Terrain levels per env (only with SimConfig.terrain), legged_gym style:
    at each episode end a fall demotes; otherwise progress = distance covered
    along the commanded direction / commanded distance promotes (>= promote)
    or demotes (< demote), judged only once the episode commanded at least
    min_cmd_dist (mostly-standing episodes keep their level). Past the top
    level an env restarts on a random level, so the easy ones stay in the mix."""

    enabled: bool = True
    init_max_level: int = 4  # starting levels are uniform in 0..this
    promote: float = 0.8
    demote: float = 0.5
    min_cmd_dist: float = 1.0  # m


@dataclass(frozen=True)
class LocoConfig:
    sim: SimConfig = field(default_factory=SimConfig)  # 50 Hz, full DR, 66-86 ms
    gait: GaitConfig = field(default_factory=GaitConfig)
    cmd: CommandConfig = field(default_factory=CommandConfig)
    steer: SteerConfig = field(default_factory=SteerConfig)  # replaces the heading hold
    rewards: dict = field(default_factory=lambda: dict(DEFAULT_REWARDS))
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)

    episode_s: float = 20.0
    history: int = 15  # actor observation history (0.3 s at 50 Hz)

    track_sigma_lin: float = 0.1  # exp kernel on squared xy velocity error
    track_sigma_ang: float = 0.1  # tight enough that ignoring a slow turn costs reward
    mean_speed_tau: float = 0.5  # s, averaging time of the velocity error
    mean_speed_scale: float = 0.03  # m/s, error that halves the mean_speed reward
    scuff_height: float = 0.006  # m, clearance at which foot_scuff has dropped to 1/e
    soft_limit: float = 0.95  # fraction of joint range before penalty

    # termination
    max_tilt: float = 0.8  # rad
    min_height: float = 0.08  # m

    @property
    def episode_steps(self) -> int:
        return int(round(self.episode_s / self.sim.control_dt))


@dataclass(frozen=True)
class PPOConfig:
    n_envs: int = 4096
    total_steps: int = 200_000_000
    unroll: int = 24
    epochs: int = 5
    minibatches: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    value_coef: float = 1.0
    entropy_coef: float = 0.002  # higher lets std drift up after the reward plateaus
    # pulls action means back inside +-bound_soft: past the env's +-1 clip the
    # return no longer depends on the action, so nothing else does (rl_games'
    # bounds loss)
    bound_coef: float = 0.01
    bound_soft: float = 0.9  # inside the +-1 clip, so standing residuals cannot park past it
    est_coef: float = 1.0  # estimator supervised loss weight
    lr: float = 1e-3
    # starting lr with --init: a trained policy's std is small, so 1e-3
    # moves it several std in one update
    init_lr: float = 1e-4
    desired_kl: float = 0.01  # adaptive lr (rsl_rl schedule)
    lr_min: float = 1e-5
    lr_max: float = 1e-2
    max_grad_norm: float = 1.0
    init_std: float = 0.4
    actor_hidden: tuple = (512, 256, 128)
    critic_hidden: tuple = (512, 256, 128)
    est_hidden: tuple = (256, 128)
    seed: int = 0
    log_every: int = 10  # iterations
    # Weights & Biases: online (live dashboard), offline (sync later with
    # `wandb sync logs/<name>/wandb/offline-run-*`), or disabled
    wandb_project: str = "scout_rl"
    wandb_entity: str = ""  # empty -> your default entity
    wandb_mode: str = "online"
    ckpt_every: int = 200
    name: str = ""  # run: logs/<name>/ and checkpoints/<name>/ (loco/train.py)
    init: str = ""  # checkpoint to start from (--init), recorded in config.json


# gait fields added after older runs were trained, at the value those runs used
# (their config.json lacks the key)
LEGACY_GAIT = {"stand_res_frac": 1.0, "dh_up": 0.5, "act_wz_weight": 0.15}


def gait_from_ckpt(cfg: LocoConfig, ckpt: str, act_wz_weight: float | None = None) -> LocoConfig:
    """`cfg` with the gait and steering the checkpoint was trained with (from
    config.json in its folder), so a policy always runs on its own controller:
    changes in this file must not silently change older policies.

    act_wz_weight overrides the saved value: policies trained at 0.15 turn
    slowly in place only with a higher one (08_NAV2_SIM.md)."""
    path = os.path.join(os.path.dirname(os.path.abspath(ckpt)), "config.json")
    if not os.path.isfile(path):
        warnings.warn(f"{path} missing: running {ckpt} with the legacy gait defaults", stacklevel=2)
        saved = {}
    else:
        with open(path) as f:
            saved = json.load(f)["loco"]

    def known(cls, values):
        names = {f.name for f in fields(cls)}
        return {k: tuple(v) if isinstance(v, list) else v for k, v in values.items() if k in names}

    kw = {**LEGACY_GAIT, **known(GaitConfig, saved.get("gait", {}))}
    if act_wz_weight is not None:
        kw["act_wz_weight"] = act_wz_weight
    steer = SteerConfig(**known(SteerConfig, saved.get("steer", {})))
    return replace(cfg, gait=replace(cfg.gait, **kw), steer=steer)


def v2_conditions(cfg: LocoConfig) -> LocoConfig:
    """The randomization loco_v2 was trained under (floor mu 0.4-1.2, fixed
    foot contact, pushes 0.3 m/s): the "normal controls" bar that any new
    policy must match (evaluate --v2-conditions)."""
    dom = replace(
        cfg.sim.domain,
        floor_friction_range=(0.4, 1.2),
        foot_contact_scale_range=(1.0, 1.0),
        push_vel_range=0.3,
    )
    return replace(cfg, sim=replace(cfg.sim, domain=dom))
