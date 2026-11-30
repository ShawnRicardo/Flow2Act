#!/usr/bin/env bash
set -Eeuo pipefail
umask 000

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
source "${REPO_ROOT}/scripts/activate_gr00t.sh"

: "${CHECKPOINT:?Set CHECKPOINT to a Flow2Act checkpoint directory}"
: "${LIBERO_PYTHON:?Set LIBERO_PYTHON to the LIBERO environment Python}"
: "${PLUS_PYTHON:?Set PLUS_PYTHON to the LIBERO-Plus environment Python}"
LIBERO_ROOT="${LIBERO_ROOT:-${REPO_ROOT}/external_dependencies/LIBERO}"
PLUS_ROOT="${PLUS_ROOT:-${REPO_ROOT}/external_dependencies/LIBERO-plus}"
CLASSIFICATION="${CLASSIFICATION:-${PLUS_ROOT}/libero/libero/benchmark/task_classification.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/results/eval/$(basename "${CHECKPOINT}")-libero-family}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
IFS=, read -r -a GPU_ARRAY <<< "${GPU_IDS}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU_IDS}"

[[ -f "${CHECKPOINT}/config.json" && -x "${LIBERO_PYTHON}" && -x "${PLUS_PYTHON}" ]]
if [[ -e "${OUTPUT_DIR}" ]]; then
    echo "Choose a new output directory; already exists: ${OUTPUT_DIR}" >&2
    exit 2
fi
mkdir -p -- "${OUTPUT_DIR}"
chmod 0777 -- "${OUTPUT_DIR}"
finish() {
    status=$?
    trap - EXIT
    if ! find -P "${OUTPUT_DIR}" -xdev \( -type d -o -type f \) -exec chmod 0777 -- {} +; then
        if [[ "${status}" -eq 0 ]]; then status=1; fi
    fi
    exit "${status}"
}
trap finish EXIT
: > "${OUTPUT_DIR}/log.log"
chmod 0777 -- "${OUTPUT_DIR}/log.log"

python -u -m gr00t_flow2act.eval_family \
    --checkpoint "${CHECKPOINT}" \
    --output-dir "${OUTPUT_DIR}" \
    --gpu-ids "${GPU_ARRAY[@]}" --base-port "${BASE_PORT:-27940}" \
    --libero-python "${LIBERO_PYTHON}" --plus-python "${PLUS_PYTHON}" \
    --libero-root "${LIBERO_ROOT}" --plus-root "${PLUS_ROOT}" --classification "${CLASSIFICATION}" \
    2>&1 | tee "${OUTPUT_DIR}/log.log"
