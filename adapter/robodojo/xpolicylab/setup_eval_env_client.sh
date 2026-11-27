#!/usr/bin/env bash
set -euo pipefail
policy_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xpl_root="$(cd "$policy_dir/../.." && pwd)"
robodojo_root="$(dirname "$xpl_root")"
[[ "$1" == RoboDojo ]]
case "${EVAL_ENV_TYPE:-sim}" in
    debug)
        export PYTHONPATH="${UNICRAFT_ROOT:?point to the pinned UniCraftV2 checkout}:$robodojo_root:$xpl_root${PYTHONPATH:+:$PYTHONPATH}"
        utils="$xpl_root/utils"
        exec bash "$utils/setup_env_client.sh" "$utils" "$policy_dir/deploy.yml" \
            "$8" "${10}" "$1" "$2" "$4" "$(basename "$policy_dir")" "$9" "$robodojo_root" "$6" "$7" "${11:-localhost}"
        ;;
    sim) ;;
    *) echo "UniCraft supports RoboDojo sim and XPolicyLab transport debug." >&2; exit 2 ;;
esac
if [[ "$8" = /* && -x "$8/bin/python" && ! -d "$8/conda-meta" ]]; then
    export PATH="$8/bin:$PATH"
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$8"
fi
exec bash "$robodojo_root/scripts/robodojo.sh" client --task "$2" --policy-name "$(basename "$policy_dir")" \
    --policy-host "${11:-localhost}" --policy-port "${10}" --env-cfg "$4" --action-type "$5" \
    --ckpt "$3" --seed "$6" --env-gpu "$7"
