#!/usr/bin/env bash
set -euo pipefail
xpl_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python -m pip install -e "${UNICRAFT_ROOT:?point to the pinned UniCraftV2 checkout}" -e "$xpl_root"
