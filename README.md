# Scout

## Motivation
A Quadruped simulator that has both a ros2 simulation as well as a pybullet simulation for Simple testing.
The physical Quadruped is inspired from the OpenQuadruped (spot-mini-mini)

## Installing
1. Clone the repo
```
git@github.com:mathewp88/scout.git
```
2. Install rosdeps
```
rosdep install --from-paths src --ignore-src -r -y
```
(If you are not in a python env, you may need to run with the ```PIP_BREAK_SYSTEM_PACKAGES=1``` flag)
3. View the robot in rviz
```
ros2 launch scout_description description.launch.py
```
4. Launch gazebo simulation
```
ros2 launch scout_gazebo gazebo.launch.py
```

## TODO

1. Finish RL gait pipeline for pybullet
2. Add noise to sensors (Low priority)
3. Fix extra sensors (Low priority)
4. Test and remove unneeded funcs in scout_gym_env.py
5. Better vel constraints to motors, possible forward reward cap
6. Only one foot contact is used. Inspect this issue
7. Improve speed of RL Loop (IMP)
