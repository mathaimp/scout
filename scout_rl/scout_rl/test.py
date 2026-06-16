import mujoco
import mujoco.viewer

# 1. Load the clean, native MuJoCo XML file you saved
model = mujoco.MjModel.from_xml_path("scout_mujoco.xml")
data = mujoco.MjData(model)

print("--- MuJoCo Model Loaded Successfully ---")
print("Robot Model Name:", model.names)
print("Total Active Visual Meshes (Group 1):", model.nmesh)

# 2. Launch the interactive viewer
# Because of the <visual> tags we set up, it will display only your STLs by default!
mujoco.viewer.launch(model, data)
