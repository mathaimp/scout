from setuptools import find_packages, setup

package_name = "scout_rl"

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
    include_package_data=True,
    package_data={
        "scout_rl": [
            "assets/*.xml",
            "assets/worlds/*.xml",
            "assets/meshes/*",
            "assets/meshes/OpenQuadruped/*",
        ],
    },
    maintainer="Mathai Mathew",
    maintainer_email="mathewp8616@gmail.com",
    description="Scout RL Implementation",
    license="BSD",
    entry_points={
        "console_scripts": [],
    },
)
