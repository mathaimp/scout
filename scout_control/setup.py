from setuptools import find_packages, setup

package_name = "scout_control"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Mathai Mathew",
    maintainer_email="mathewp8616@gmail.com",
    description="Control Algorithms for Scout",
    license="BSD",
    entry_points={
        "console_scripts": [
            "scout_pybullet = scout_control.Interfaces.scout_pybullet:main",
            "switch_movement = scout_control.switch_movement:main",
        ],
    },
)
