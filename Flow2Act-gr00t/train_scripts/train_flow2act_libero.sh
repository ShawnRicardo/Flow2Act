#!/usr/bin/env bash
set -Eeuo pipefail
umask 000

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
source "${REPO_ROOT}/scripts/activate_gr00t.sh"

# 直接修改默认值；包含当前观测：1=无历史，3=当前+t-10+t-20。
MEMORY_LENGTH="${MEMORY_LENGTH:-1}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-${REPO_ROOT}/checkpoints/GR00T-N1.7-3B}"
VLM_PATH="${VLM_PATH:-${REPO_ROOT}/checkpoints/Cosmos-Reason2-2B}"
DATASET_ROOT="${DATASET_ROOT:-${REPO_ROOT}/data/libero_lerobot}"
TEACHER_WEIGHTS_DIR="${TEACHER_WEIGHTS_DIR:-${REPO_ROOT}/checkpoints/da3_flow2act}"
MOTION_CACHE_ROOT="${MOTION_CACHE_ROOT:-${REPO_ROOT}/data/libero4mix_motion3d_flow2act}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/results/train/Flow2Act/libero4mix}"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"

NNODES="${NNODES:-${MLP_WORKER_NUM:-1}}"
NPROC_PER_NODE="${NPROC_PER_NODE:-${RESOURCE_GPU:-8}}"
NODE_RANK="${NODE_RANK:-${MLP_ROLE_INDEX:-}}"
MASTER_ADDR="${MASTER_ADDR:-${MLP_WORKER_0_HOST:-}}"
if [[ "${NNODES}" == 1 ]]; then
    NODE_RANK="${NODE_RANK:-0}"
    MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
fi
MASTER_PORT="${MASTER_PORT:-${MLP_WORKER_0_PORT:-29650}}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 "$((NPROC_PER_NODE-1))")}"
export CUDA_VISIBLE_DEVICES

# 累积后的有效 batch；每卡 BS = GBS / GA / WORLD_SIZE。
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-256}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
MAX_STEPS="${MAX_STEPS:-30000}"
SAVE_STEPS="${SAVE_STEPS:-5000}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-5}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
MIN_LEARNING_RATE="${MIN_LEARNING_RATE:-5e-7}"
SEED="${SEED:-42}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
SHARD_SIZE="${SHARD_SIZE:-1024}"
NUM_SHARDS_PER_EPOCH="${NUM_SHARDS_PER_EPOCH:-100000}"
GEO_LOSS_WEIGHT="${GEO_LOSS_WEIGHT:-0.02}"
MOTION_2D_LOSS_WEIGHT="${MOTION_2D_LOSS_WEIGHT:-1.0}"
MOTION_3D_LOSS_WEIGHT="${MOTION_3D_LOSS_WEIGHT:-0.1}"
USE_WANDB="${USE_WANDB:-0}"
TUNE_LLM="${TUNE_LLM:-1}"
TUNE_VISUAL="${TUNE_VISUAL:-1}"
USE_DDP="${USE_DDP:-0}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-0}"

WORLD_SIZE=$((NNODES * NPROC_PER_NODE))
[[ -n "${NODE_RANK}" && -n "${MASTER_ADDR}" ]] || { echo "Multi-node launch requires NODE_RANK and MASTER_ADDR" >&2; exit 2; }
(( NNODES > 0 && NPROC_PER_NODE > 0 && NODE_RANK >= 0 && NODE_RANK < NNODES )) || { echo "Invalid node topology" >&2; exit 2; }
(( GLOBAL_BATCH_SIZE > 0 && GRADIENT_ACCUMULATION_STEPS > 0 && GLOBAL_BATCH_SIZE % (WORLD_SIZE * GRADIENT_ACCUMULATION_STEPS) == 0 )) || { echo "GLOBAL_BATCH_SIZE must be positive and divisible by WORLD_SIZE * GRADIENT_ACCUMULATION_STEPS (GA must be positive)" >&2; exit 2; }
if (( NNODES > 1 )) && [[ "${MASTER_ADDR}" == 127.0.0.1 || "${MASTER_ADDR}" == localhost ]]; then
    echo "Multi-node training requires a reachable master address" >&2
    exit 2
fi

# 按关键超参数自动命名，各节点使用相同目录；OUTPUT_DIR 可显式覆盖。
EXPERIMENT_NAME="motion3d-L${MEMORY_LENGTH}-${WORLD_SIZE}gpu-gbs${GLOBAL_BATCH_SIZE}-ga${GRADIENT_ACCUMULATION_STEPS}-steps${MAX_STEPS}"
EXPERIMENT_NAME+="-lr${LEARNING_RATE}-minlr${MIN_LEARNING_RATE}-geo${GEO_LOSS_WEIGHT}-m2d${MOTION_2D_LOSS_WEIGHT}-m3d${MOTION_3D_LOSS_WEIGHT}"
EXPERIMENT_NAME+="-llm${TUNE_LLM}-vis${TUNE_VISUAL}-seed${SEED}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT}/${EXPERIMENT_NAME}}"

VISIBLE_COUNT="$(python -c 'import torch; print(torch.cuda.device_count())')"
(( VISIBLE_COUNT == NPROC_PER_NODE )) || { echo "NPROC_PER_NODE=${NPROC_PER_NODE}, actual visible GPUs=${VISIBLE_COUNT}" >&2; exit 2; }
[[ -d "${BASE_MODEL_PATH}" && -d "${DATASET_ROOT}" ]] || { echo "Missing base model or dataset root" >&2; exit 2; }
python - "${OUTPUT_DIR}" "${RESUME_CHECKPOINT}" "${NODE_RANK}" <<'PY'
import sys
from gr00t_flow2act.launch_finetune import validate_output

# Only node zero checks freshness: it may create artifacts before other nodes arrive.
validate_output(sys.argv[1], resume=bool(sys.argv[2]) or int(sys.argv[3]) != 0)
PY

# Python performs input validation and rejects fresh nonempty output roots.
ARGS=(
    --memory-length "${MEMORY_LENGTH}"
    --base-model-path "${BASE_MODEL_PATH}" --dataset-root "${DATASET_ROOT}"
    --vlm-path "${VLM_PATH}"
    --teacher-weights-dir "${TEACHER_WEIGHTS_DIR}" --motion-cache-root "${MOTION_CACHE_ROOT}"
    --output-dir "${OUTPUT_DIR}" --num-gpus "${WORLD_SIZE}"
    --global-batch-size "${GLOBAL_BATCH_SIZE}" --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS}"
    --supervised-action-horizon 16 --future-horizon 10 --execute-horizon 10
    --max-steps "${MAX_STEPS}" --save-steps "${SAVE_STEPS}" --save-total-limit "${SAVE_TOTAL_LIMIT}"
    --learning-rate "${LEARNING_RATE}" --min-learning-rate "${MIN_LEARNING_RATE}"
    --weight-decay 1e-5 --warmup-ratio 0.05 --seed "${SEED}"
    --dataloader-num-workers "${DATALOADER_NUM_WORKERS}" --shard-size "${SHARD_SIZE}"
    --num-shards-per-epoch "${NUM_SHARDS_PER_EPOCH}"
    --geo-loss-weight "${GEO_LOSS_WEIGHT}" --motion-2d-loss-weight "${MOTION_2D_LOSS_WEIGHT}" --motion-3d-loss-weight "${MOTION_3D_LOSS_WEIGHT}"
    --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08
)
[[ -z "${RESUME_CHECKPOINT}" ]] || ARGS+=(--resume-checkpoint "${RESUME_CHECKPOINT}")
[[ "${USE_WANDB}" != 1 ]] || ARGS+=(--use-wandb)
[[ "${TUNE_LLM}" != 1 ]] || ARGS+=(--tune-llm)
[[ "${TUNE_VISUAL}" != 1 ]] || ARGS+=(--tune-visual)
[[ "${TUNE_LLM}" != 0 ]] || ARGS+=(--no-tune-llm)
[[ "${TUNE_VISUAL}" != 0 ]] || ARGS+=(--no-tune-visual)
[[ "${USE_DDP}" != 1 ]] || ARGS+=(--use-ddp)
[[ "${GRADIENT_CHECKPOINTING}" != 1 ]] || ARGS+=(--gradient-checkpointing)

echo "Flow2Act, memory=${MEMORY_LENGTH}, output=${OUTPUT_DIR}"
echo "nodes=${NNODES}, GPUs/node=${NPROC_PER_NODE}, rank=${NODE_RANK}, master=${MASTER_ADDR}:${MASTER_PORT}, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "world=${WORLD_SIZE}, per-device batch=$((GLOBAL_BATCH_SIZE/GRADIENT_ACCUMULATION_STEPS/WORLD_SIZE)), global forward batch=$((GLOBAL_BATCH_SIZE/GRADIENT_ACCUMULATION_STEPS)), accumulation=${GRADIENT_ACCUMULATION_STEPS}, effective optimizer batch=${GLOBAL_BATCH_SIZE}"
echo "learning rate: peak=${LEARNING_RATE}, cosine minimum=${MIN_LEARNING_RATE}, warmup ratio=0.05"

finalize_permissions() {
    local train_status=$?
    local permission_status=0
    trap - EXIT
    if [[ -d "${OUTPUT_DIR}" && ! -L "${OUTPUT_DIR}" ]]; then
        find -P "${OUTPUT_DIR}" -xdev \( -type d -o -type f \) -exec chmod 0777 -- {} + || permission_status=$?
    fi
    if (( train_status != 0 )); then exit "${train_status}"; fi
    exit "${permission_status}"
}
if (( NODE_RANK == 0 )); then trap finalize_permissions EXIT; fi

torchrun --nnodes="${NNODES}" --nproc-per-node="${NPROC_PER_NODE}" --node-rank="${NODE_RANK}" \
    --master-addr="${MASTER_ADDR}" --master-port="${MASTER_PORT}" \
    --module gr00t_flow2act.launch_finetune "${ARGS[@]}" "$@"
