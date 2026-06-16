import mujoco
import mujoco.viewer
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent

model = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "worlds" / "plane.xml"))

data = mujoco.MjData(model)

stand_pose = np.array(
    [
        0.15192765,
        0.7552236,
        -1.5104472,
        -0.15192765,
        0.7552236,
        -1.5104472,
        0.15192765,
        0.7552236,
        -1.5104472,
        -0.15192765,
        0.7552236,
        -1.5104472,
    ]
)

data.qpos[7:] = stand_pose
data.ctrl[:] = stand_pose
data.qpos[2] = 0.20

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        # data.ctrl[:] = stand_pose
        #
        mujoco.mj_step(model, data)
        viewer.sync()
