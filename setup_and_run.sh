#!/usr/bin/env bash
# Run in a local terminal with internet and GPU access.
set -Eeuo pipefail
ACT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ACT_ROOT"
mkdir -p runs .cache
exec > >(tee -a runs/setup.log) 2>&1
trap 'printf "Setup/run failed at line %s. See runs/setup.log and per-task pipeline.log files.\n" "$LINENO" >&2' ERR

command -v uv >/dev/null || { echo 'uv is required; it was found on this machine during setup.'; exit 1; }
echo 'Checking download access...'
python3 - <<'PY'
import socket
for host in ['pypi.org', 'files.pythonhosted.org', 'download.pytorch.org', 'drive.google.com', 'github.com']:
    try:
        socket.getaddrinfo(host, 443)
    except OSError as exc:
        raise SystemExit(f'Cannot resolve {host}: {exc}. Run this script in your normal terminal with network access.')
print('DNS checks passed.')
PY

export UV_CACHE_DIR="$ACT_ROOT/.cache/uv"
export UV_HTTP_TIMEOUT=30
export UV_HTTP_RETRIES=1
export UV_PYTHON_INSTALL_DIR="$ACT_ROOT/.cache/python"
export MPLBACKEND=Agg
export MPLCONFIGDIR="$ACT_ROOT/.cache/matplotlib"
export IPYTHONDIR="$ACT_ROOT/.cache/ipython"
export TORCH_HOME="$ACT_ROOT/.cache/torch"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$ACT_ROOT/detr${PYTHONPATH:+:$PYTHONPATH}"

if [[ ! -x .venv-act/bin/python ]]; then
    uv venv --python 3.11 .venv-act
fi
ACT_PYTHON="$ACT_ROOT/.venv-act/bin/python"
uv pip install --python "$ACT_PYTHON" torch==2.7.1 torchvision==0.22.1 \
    --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$ACT_PYTHON" \
    mujoco==2.3.7 dm_control==1.0.14 'numpy<2' 'opencv-python<4.12' \
    pyquaternion pyyaml rospkg pexpect matplotlib einops packaging h5py ipython tqdm gdown==5.2.0

echo 'Checking a real GPU operation and simulator rendering...'
"$ACT_PYTHON" - <<'PY'
import numpy as np
import torch
from sim_env import make_sim_env, BOX_POSE
from utils import sample_box_pose, sample_insertion_pose
if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable. Run nvidia-smi in your normal terminal to check host GPU access.')
x = torch.randn(64, 64, device='cuda')
y = x @ x
torch.cuda.synchronize()
print('GPU:', torch.cuda.get_device_name(0), 'matrix operation passed')
for task, pose in [('sim_transfer_cube_scripted', sample_box_pose),
                   ('sim_insertion_scripted', lambda: np.concatenate(sample_insertion_pose()))]:
    BOX_POSE[0] = pose()
    env = make_sim_env(task)
    frame = env.reset().observation['images']['top']
    assert frame.shape == (480, 640, 3), frame.shape
    print('Rendered:', task, frame.shape)
    env.close()
PY

"$ACT_PYTHON" download_benchmarks.py
echo 'Starting all four benchmarks: 2000 epochs, 50 evaluation videos, three conflict demos per task.'
"$ACT_PYTHON" -u run_all_benchmarks.py --workers 1 "$@"
