from setuptools import find_packages, setup
from pathlib import Path

package_name = "scout_pybullet"

install_requires = []
this_dir = Path(__file__).parent
requirements_path = this_dir / "requirements.txt"
if requirements_path.exists():
    with open(requirements_path) as f:
        install_requires = [line.strip() for line in f if line.strip()]

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=install_requires,
    zip_safe=True,
    maintainer="Mathai Mathew",
    maintainer_email="mathewp8616@gmail.com",
    description="Scout RL Pybullet Sim",
    license="BSD",
    entry_points={
        "console_scripts": [
            "train = scout_pybullet.training.train:main",
            "eval = scout_pybullet.training.eval:main",
            "env_test = scout_pybullet.training.env_test:main",
        ],
    },
)
