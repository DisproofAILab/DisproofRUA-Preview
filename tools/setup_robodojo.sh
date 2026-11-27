#!/usr/bin/env bash
# Install pinned native runtime without advancing RoboDojo's submodules.
set -euo pipefail

native_root="${1:?usage: setup_robodojo.sh /absolute/RoboDojo}"
runtime_python="${2:?provide the isolated Python 3.11 executable}"
uv_binary="${UV_BINARY:-/root/.local/bin/uv}"
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y TERM=xterm-256color
export UV_CONCURRENT_DOWNLOADS=24 UV_HTTP_TIMEOUT=300 UV_HTTP_RETRIES=5

if [ "$(id -u)" = 0 ]; then
  apt-get update
  apt-get install -y libxt6 libglu1-mesa libvulkan1 libegl1 libgl1 libx11-6 libxext6 libxrender1 \
    build-essential cmake ffmpeg git-lfs aria2
fi

test "$(git -C "$native_root" rev-parse HEAD)" = cb2a37d58dbbeb2777b0c2b30e97ecb8ab91095c
cd "$native_root"
"$uv_binary" pip install --python "$runtime_python" -r scripts/requirements.txt \
  opencv-python-headless==4.11.0.86 pillow matplotlib scipy==1.15.3 scikit-learn \
  numpy==1.26.0 packaging==23.0 typing_extensions==4.12.2 filelock==3.13.1 \
  websockets==12.0 click==8.1.7 psutil==5.9.8 wheel==0.45.1 starlette==0.45.3 \
  warp-lang==1.11.0 'onnx>=1.18,<1.22' 'ipython<9' virtualenv==20.30.0
"$uv_binary" pip install --python "$runtime_python" torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
  --index-url https://download.pytorch.org/whl/cu128
"$uv_binary" pip install --python "$runtime_python" 'isaacsim[all,extscache]==5.1.0' \
  --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match

export PATH="$(dirname "$runtime_python"):$PATH"
cd "$native_root/third_party/IsaacLab"
./isaaclab.sh --install none
cd "$native_root/third_party/curobo"
"$runtime_python" -m pip install -e '.[cu12]' --no-build-isolation
cd "$native_root"
"$uv_binary" pip install --python "$runtime_python" numpy==1.26.0 scipy==1.15.3 packaging==23.0 \
  typing_extensions==4.12.2 filelock==3.13.1 websockets==12.0 click==8.1.7 psutil==5.9.8 \
  wheel==0.45.1 starlette==0.45.3 warp-lang==1.11.0 'pytest<9' 'ipython<9' \
  'onnx>=1.18,<1.22' virtualenv==20.30.0 httpx tomli-w shapely==2.1.2
for attempt in $(seq 1 600); do
  test -d "$native_root/Assets/Robots" && break
  sleep 3
done
test -d "$native_root/Assets/Robots"
"$runtime_python" utils/update_embodiment_config_path.py
"$runtime_python" -c 'from curobo.inverse_kinematics import InverseKinematics; import isaaclab; print("Native packages installed")'
