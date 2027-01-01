
export PIP_NO_CACHE_DIR=1

# ffmpeg is needed by torchcodec to write evaluation videos
if [ "$RUNNER_OS" = "Linux" ]; then
  sudo apt-get update
  sudo apt-get install -y ffmpeg
fi

python -m pip install --upgrade pip
python -m pip install flake8 pytest pytest-cov hydra-core tqdm
# python -m pip install torchrl
python -m pip install torch_geometric

if [ -f requirements.txt ]; then pip install -r requirements.txt; fi

cd ../BenchMARL
pip install -e .
