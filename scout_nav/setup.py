import os
from glob import glob

from setuptools import find_packages, setup

package_name = "scout_nav"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Mathai Mathew",
    maintainer_email="mathewp8616@gmail.com",
    description="SCOUT navigation: lidar-inertial odometry (RKO-LIO) and Nav2 configuration",
    license="BSD",
    entry_points={
        "console_scripts": ["imu_converter = scout_nav.imu_converter:main"],
    },
)
