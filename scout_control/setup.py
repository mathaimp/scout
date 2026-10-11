import os
from glob import glob

from setuptools import find_packages, setup

package_name = "scout_control"

setup(
    name=package_name,
    version="0.2.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Mathai Mathew",
    maintainer_email="mathewp8616@gmail.com",
    description="Scout locomotion on ROS: scout_rl policy runtime and Gazebo adapter",
    license="BSD",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "loco_node = scout_control.loco_node:main",
            "gazebo_streamer = scout_control.gazebo_streamer:main",
        ],
    },
)
