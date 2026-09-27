from scout_rl.configs.base import LocomotionConfig

# stage 1 curriculum: forward walking only, but including slow and zero
# commands — the policy first learns to stand and balance blind, then
# walks. widen ranges (and restore vy/wz) once forward gait is reliable
baseline = LocomotionConfig(
    vx_range=(0.0, 0.8),
    vy_range=(0.0, 0.0),
    wz_range=(0.0, 0.0),
)
