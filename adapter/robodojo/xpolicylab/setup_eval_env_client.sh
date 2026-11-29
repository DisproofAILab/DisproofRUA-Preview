#!/usr/bin/env bash
set -euo pipefail
policy_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xpl_root="$(cd "$policy_dir/../.." && pwd)"
robodojo_root="$(dirname "$xpl_root")"
[[ "$1" == RoboDojo ]]
if [[ "${EVAL_ENV_TYPE:-sim}" != sim ]]; then
    echo "Disproof RUA RoboDojo requires EVAL_ENV_TYPE=sim." >&2
    exit 2
fi
if [[ "$8" = /* && -x "$8/bin/python" && ! -d "$8/conda-meta" ]]; then
    export PATH="$8/bin:$PATH"
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$8"
fi
exec bash "$robodojo_root/scripts/robodojo.sh" client --task "$2" --policy-name "$(basename "$policy_dir")" \
    --policy-host "${11:-localhost}" --policy-port "${10}" --env-cfg "$4" --action-type "$5" \
    --ckpt "$3" --seed "$6" --env-gpu "$7"
