import os

os.environ["XLA_FLAGS"] = "--xla_gpu_triton_gemm_any=true"

import warp as wp

wp.init()

import numpy as np

np.bool = np.bool_

import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx

from scout_rl.constants import SCENE_XML, GYRO_SENSOR, FOOT_FORCE_SENSORS, FOOT_SITES
from scout_rl.configs.base import LocomotionConfig
from scout_rl.observations import get_obs

cfg = LocomotionConfig()

# load model
mj_model = mujoco.MjModel.from_xml_path(SCENE_XML)
mjx_model = mjx.put_model(mj_model, impl="warp")

# look up IDs
imu_site_id = mj_model.site("imu").id


def sensor_adr(name):
    sid = mj_model.sensor(name).id
    return mj_model.sensor_adr[sid]


gyro_adr = sensor_adr(GYRO_SENSOR)
foot_force_adrs = jp.array([sensor_adr(name) for name in FOOT_FORCE_SENSORS])

# make data in standing pose
data = mjx.make_data(mj_model, impl="warp", naconmax=8, njmax=32)
qpos = data.qpos.at[2].set(cfg.stand_height)
qpos = qpos.at[3].set(1.0)
qpos = qpos.at[7:].set(cfg.stand_pose)
data = data.replace(qpos=qpos, ctrl=cfg.stand_pose)
data = mjx.forward(mjx_model, data)


# step a few times to settle
@jax.jit
def run(data):
    def step(data, _):
        return mjx.step(mjx_model, data), None

    return jax.lax.scan(step, data, None, length=200)[0]


data = run(data)

# build observation
command = jp.array([0.5, 0.0, 0.0])
last_action = jp.zeros(12)

obs = get_obs(
    data=data,
    command=command,
    last_action=last_action,
    stand_pose=cfg.stand_pose,
    imu_site_id=imu_site_id,
    gyro_adr=gyro_adr,
    foot_force_adrs=foot_force_adrs,
    contact_threshold=cfg.contact_threshold,
)

print("obs shape:", obs.shape)
print("any NaN:  ", jp.any(jp.isnan(obs)))
print()
print("gyro:          ", obs[0:3])
print("gravity:       ", obs[3:6])
print("joint_pos:     ", obs[6:18])
print("joint_vel:     ", obs[18:30])
print("foot_contacts: ", obs[30:34])
print("last_action:   ", obs[34:46])
print("command:       ", obs[46:49])
