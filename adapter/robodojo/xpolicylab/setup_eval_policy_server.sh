#!/usr/bin/env bash
set -euo pipefail
policy_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xpl_root="$(cd "$policy_dir/../.." && pwd)"
robodojo_root="$(dirname "$xpl_root")"
export PYTHONPATH="${DISPROOF_RUA_ROOT:?point to the pinned DisproofRUA checkout}:$robodojo_root${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$7"
if [[ "$8" = /* && -x "$8/bin/python" && ! -d "$8/conda-meta" ]]; then
    export PATH="$8/bin:$PATH"
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$8"
fi
cd "$robodojo_root"
exec python "$xpl_root/setup_policy_server.py" --config_path "$policy_dir/deploy.yml" \
    --overrides "bench_name=$1" "task_name=$2" "ckpt_name=$3" "env_cfg_type=$4" \
    "action_type=$5" "seed=$6" "port=$9" "host=${10:-localhost}" "policy_name=$(basename "$policy_dir")"
