#  Copyright (c) Meta Platforms, Inc. and affiliates.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
#
import os
import pathlib
from pathlib import Path

from setuptools import find_packages, setup


def package_files(directory):
    paths = []
    for path, _, filenames in os.walk(directory):
        for filename in filenames:
            paths.append(os.path.join("..", path, filename))
    return paths


def get_version():
    """Gets the benchmarl version."""
    path = CWD / "benchmarl" / "__init__.py"
    content = path.read_text()

    for line in content.splitlines():
        if line.startswith("__version__"):
            return line.strip().split()[-1].strip().strip('"')
    raise RuntimeError("bad version data in __init__.py")


CWD = pathlib.Path(__file__).absolute().parent

extra_files = package_files(
    str(
        Path(os.path.dirname(os.path.realpath(__file__)))
        / Path("benchmarl")
        / Path("conf")
    )
)

setup(
    name="benchmarl",
    version=get_version(),
    description="BenchMARL",
    url="https://github.com/facebookresearch/BenchMARL",
    author="Matteo Bettini",
    author_email="mb2389@cl.cam.ac.uk",
    install_requires=[
        "torchrl>=0.14.1,<0.16",
        "tqdm",
        "hydra-core",
        # These torchcodec versions need torch>=2.11, but don't declare it
        "torchcodec>=0.12",
        "torch>=2.11",
        "numpy",
    ],
    extras_require={
        "vmas": ["vmas>=1.3.4"],
        "pettingzoo": [
            # PettingZoo 1.26 removed the MPE tasks and Waterworld
            "pettingzoo>=1.24.3,<1.26",
            # Requirements of the MPE and SISL tasks. The PettingZoo extras need
            # box2d-py, which has no wheels for recent Python versions, and allow
            # pymunk 7, which doesn't work with Waterworld.
            "box2d",
            "pygame",
            "pymunk<7",
            "scipy",
        ],
        "mamujoco": [
            # Robotics main replaces mamujoco_v1 with the PettingZoo registry.
            "gymnasium-robotics>=1.4.0,<1.5",
            # CoupledHalfCheetah requires the pre-3.6 tendon Jacobian API.
            "mujoco>=3.4,<3.6",
            "pettingzoo>=1.24.3,<1.29",
        ],
        "meltingpot": ["dm-meltingpot"],
        "gnn": ["torch_geometric"],
        "logging": ["moviepy", "wandb"],
    },
    packages=find_packages(),
    include_package_data=True,
    package_data={"": extra_files},
)
