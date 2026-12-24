# Sourced by the data scripts: repo root as cwd, .env loaded, RAW_DIR (raw downloads) defaulting to ${DATA_ROOT}/raw.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
_preset=$(export -p)                                        # variables already set win over .env (as in python)
set -a; [ -f .env ] && source .env; set +a
eval "$_preset"
: "${DATA_ROOT:?set DATA_ROOT in .env}"
export RAW_DIR="${RAW_DIR:-$DATA_ROOT/raw}"
export HF_HUB_OFFLINE=0                                     # these scripts download
# --lists a.json b.json -> LIST_ARGS for prepare_data (default: the training + validation clips)
LIST_ARGS=()
parse_lists() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --lists) shift; LIST_ARGS=(--lists); while [ $# -gt 0 ] && [[ "$1" != --* ]]; do LIST_ARGS+=("$1"); shift; done ;;
      *) REST+=("$1"); shift ;;
    esac
  done
}
REST=()
