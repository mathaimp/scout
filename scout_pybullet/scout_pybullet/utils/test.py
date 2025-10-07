import pybullet as p
import pybullet_data
import time
from ament_index_python.packages import get_package_share_directory
import os

scout_desc_share = get_package_share_directory("scout_description")
scout_path = os.path.join(scout_desc_share, "urdf", "scout_pybullet.urdf")
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
startPos = [0, 0, 0.3]
plane = p.loadURDF("plane.urdf")
robot = p.loadURDF(scout_path, startPos)
number_of_joints = p.getNumJoints(robot)
for joint_number in range(number_of_joints):
    info = p.getJointInfo(robot, joint_number)
    print(info[0], " : ", info[1])
p.setGravity(0, 0, -10)

while True:
    p.stepSimulation()
    time.sleep(1.0 / 240)
