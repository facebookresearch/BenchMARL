#!/usr/bin/env bash
set -e

python -m pip install -e ".[mamujoco]"
sudo apt-get install -y --no-install-recommends xvfb xauth libgl1-mesa-dri libglx-mesa0
