#!/usr/bin/env bash
set -euo pipefail
xpl_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python -m pip install -e "${DISPROOF_RUA_ROOT:?point to the pinned DisproofRUA checkout}" -e "$xpl_root"
