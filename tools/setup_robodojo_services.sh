#!/usr/bin/env bash
# Reuse the validated optional-service payload; keep its environment out of Isaac.
set -euo pipefail
payload="${1:?provide the pinned model payload directory}"
project="${2:?provide the uploaded UniCraft checkout}"
base_python="${3:?provide Python 3.11}"
uv_binary="${UV_BINARY:-/root/.local/bin/uv}"
export UV_CONCURRENT_DOWNLOADS=24 UV_HTTP_TIMEOUT=300 SAM2_BUILD_CUDA=0
export UV_CACHE_DIR="${UV_CACHE_DIR:-/root/.cache/uv-services}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_HOME=/usr/local/cuda
mkdir -p /workspace/model/source /workspace/results
command -v aria2c >/dev/null
tar -xf "$payload/model_source.tar" -C /workspace/model/source
"$base_python" "$payload/download_weights.py" > /workspace/results/weight_downloads.log 2>&1 &
weights_pid=$!
test -x /workspace/inference-env/bin/python || "$uv_binary" venv /workspace/inference-env --python "$base_python"
"$uv_binary" pip install --python /workspace/inference-env/bin/python torch==2.6.0 torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cu124
"$uv_binary" pip install --python /workspace/inference-env/bin/python -r "$payload/requirements-model.txt" \
    setuptools==69.5.1 wheel iopath tomli-w shapely==2.1.2
"$uv_binary" pip install --python /workspace/inference-env/bin/python --no-build-isolation \
    'SAM-2 @ git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4'
wait "$weights_pid"
export PYTHONPATH="/workspace/model/source:$project/src:$project"
export GRASPGENX_CHECKPOINT_DIR=/workspace/model/checkpoints
export GRASPGENX_GRIPPER_CFG_DIR=/workspace/model/source/assets
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
/workspace/inference-env/bin/python -u -m tools.grasp_model_server \
    --checkpoints /workspace/model/checkpoints/release --port 8098 \
    --record-directory /workspace/results/model_requests > /workspace/results/grasp_service.log 2>&1 &
grasp_pid=$!
/workspace/inference-env/bin/python -u -m tools.perception_server \
    --checkpoint /workspace/model/sam2.1_hiera_tiny.pt --device cuda --port 8097 \
    > /workspace/results/segmentation_service.log 2>&1 &
segmentation_pid=$!
printf '%s %s\n' "$grasp_pid" "$segmentation_pid" > /workspace/results/model_service_pids
wait "$grasp_pid" "$segmentation_pid"
