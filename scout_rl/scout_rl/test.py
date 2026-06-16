import mujoco
import mujoco.viewer
from pathlib import Path

ROOT = Path(__file__).resolve().parent

model = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "worlds" / "plane.xml"))

data = mujoco.MjData(model)

mujoco.mj_forward(model, data)
mujoco.viewer.launch(model, data)
