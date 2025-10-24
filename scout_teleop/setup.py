from setuptools import find_packages, setup

package_name = "scout_teleop"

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
    description="Teleop Control for Scout",
    license="BSD",
    entry_points={
        "console_scripts": [
            "joy_node = scout_teleop.joy_node:main",
            "key_listener = scout_teleop.key_listener:main",
        ],
    },
)
