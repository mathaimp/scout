from setuptools import find_packages, setup

package_name = "scout_hardware"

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
    description="Scout hardware: ESP32 servo link (micro-ROS) and pose commands",
    license="MIT",
    entry_points={
        "console_scripts": ["pose = scout_hardware.pose:main"],
    },
)
