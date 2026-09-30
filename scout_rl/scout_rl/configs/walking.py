from scout_rl.configs.base import LocomotionConfig

# stage 2 curriculum: all directions + speeds + commanded heights in one
# command-conditioned policy (playground/WTW style, vs upstream's
# separate per-direction policies). 10% of sampled commands are zeroed
# (stand at default height).
baseline = LocomotionConfig(
    vx_range=(-0.5, 0.6),
    vy_range=(-0.3, 0.3),
    wz_range=(-0.5, 0.5),
)
