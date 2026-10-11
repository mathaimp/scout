from setuptools import find_packages, setup

package_name = "scout_teleop"

setup(
    name=package_name,
    version="0.2.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Mathai Mathew",
    maintainer_email="mathewp8616@gmail.com",
    description="Gamepad teleop for Scout: /joy -> /cmd_vel + locomotion mode requests",
    license="BSD",
    entry_points={
        "console_scripts": [
            "teleop_node = scout_teleop.teleop_node:main"
        ],
    },
)
