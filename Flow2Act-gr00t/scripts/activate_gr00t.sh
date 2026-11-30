#!/usr/bin/env bash
# Source the project environment; FFmpeg 4–7 shared libraries are required.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "Source this script: source scripts/activate_gr00t.sh" >&2
    exit 1
fi
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GR00T_ENV_PATH="${GR00T_ENV_PATH:-${PROJECT_ROOT}/.venv}"
if [[ ! -f "${GR00T_ENV_PATH}/bin/activate" ]]; then
    echo "Missing environment: ${GR00T_ENV_PATH}; run uv sync --frozen --extra dev --python 3.12." >&2
    return 1
fi
source "${GR00T_ENV_PATH}/bin/activate"
if [[ -n "${GR00T_FFMPEG_PREFIX:-}" ]]; then
    export PATH="${GR00T_FFMPEG_PREFIX}/bin:${PATH}"
    export LD_LIBRARY_PATH="${GR00T_FFMPEG_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "Install FFmpeg 4–7, or set GR00T_FFMPEG_PREFIX to its installation prefix." >&2
    return 1
fi
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
