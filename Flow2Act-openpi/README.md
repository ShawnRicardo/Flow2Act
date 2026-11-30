# Run Flow2Act on LIBERO (Simulation)

> This example trains **Flow2Act** on **LIBERO** and evaluates it on **LIBERO** and **LIBERO-Plus**.<br>
> We use **OpenPI π0.5 (JAX)** as the base model.

Use `Flow2Act-openpi/` as the root directory for all steps below.

```bash
cd ./Flow2Act-openpi
```

## 1. Environmental Setup

### 1.1 Policy Environment

Use Linux with NVIDIA GPUs and Python 3.11:

```bash
sudo apt-get install -y ffmpeg
pip install uv
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
export PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src"
```

### 1.2 Preprocessing Environment

Use a separate PyTorch environment to prepare the DA3 weights and motion cache.

```bash
conda create -n flow2act-preprocess python=3.11 -y
conda run -n flow2act-preprocess pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121
conda run -n flow2act-preprocess pip install -r requirements/preprocess_flow2act.txt
```

## 2. Data and Checkpoint Preparation

### 2.1 LIBERO Dataset and Pretrained Weights

Prepare the four LIBERO datasets in LeRobot v2.1 format from
[IPEC-COMMUNITY's LIBERO collection](https://huggingface.co/collections/IPEC-COMMUNITY/libero-benchmark-dataset).
Prepare the official **JAX Orbax π0.5 base parameters** and PaliGemma tokenizer from
[OpenPI](https://github.com/Physical-Intelligence/openpi).

To prepare the DA3 weights and motion cache, download [Track4World](https://huggingface.co/TencentARC/Track4World/tree/main)
(`track4world_da3.pth`), [DA3 Nested](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1/tree/main)
(`config.json` and `model.safetensors`), and
[ConvNeXt Tiny](https://download.pytorch.org/models/convnext_tiny-983f1562.pth).
Arrange these local resources as follows:

```text
data/libero_lerobot/
  libero_10_no_noops_1.0.0_lerobot/
  libero_goal_no_noops_1.0.0_lerobot/
  libero_object_no_noops_1.0.0_lerobot/
  libero_spatial_no_noops_1.0.0_lerobot/
checkpoints/
  openpi-assets/checkpoints/pi05_base/params/
  big_vision/paligemma_tokenizer.model
  Track4World/
    track4world_da3.pth
    DA3NESTED-GIANT-LARGE-1.1/{config.json,model.safetensors}
    torchvision/convnext_tiny-983f1562.pth
```

### 2.2 Weight Extraction and Motion Cache Export

Extract the DA3 weights and export the motion cache:

```bash
conda run --no-capture-output -n flow2act-preprocess python preprocess/extract_da3_weights_flow2act.py \
  --checkpoint checkpoints/Track4World/track4world_da3.pth \
  --output-dir checkpoints/da3_flow2act
conda run --no-capture-output -n flow2act-preprocess bash preprocess/export_motion_flow2act.sh
```

This creates `checkpoints/da3_flow2act/da3_giant_flow2act.safetensors` and
`data/libero4mix_motion3d_flow2act/`, including 2D/3D targets and validity masks.

## 3. Training

```bash
GLOBAL_BATCH_SIZE=256 GA=1 \
NUM_GPUS=4 FSDP_DEVICES=4 CUDA_VISIBLE_DEVICES=0,1,2,3 \
MAX_STEPS=30000 SAVE_INTERVAL=5000 \
bash train_scripts/train_pi05_libero_flow2act.sh
```

## 4. Inference and Evaluation

### 4.1 Policy Inference

Download the released checkpoint (`openpi/`) from [Hugging Face](https://huggingface.co/ShawnRicardo/Flow2Act-HF/tree/main/openpi) or [ModelScope](https://modelscope.cn/models/ShawnRicardo/Flow2Act-MS/files). Keep the full directory, including its tokenizer and normalization statistics:

```bash
CHECKPOINT="/path/to/openpi"
.venv/bin/python scripts/serve_policy_flow2act.py \
  --checkpoint "$CHECKPOINT" --port 8000
```

### 4.2 Simulator Setup

Install [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) in separate environments:

```bash
sudo apt-get install -y unzip libegl1 libgl1 libglvnd0 libmagickwand-dev

git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/libero
git -C third_party/libero checkout f78abd68ee283de9f9be3c8f7e2a9ad60246e95c
conda create -n flow2act-libero python=3.10 -y
conda run -n flow2act-libero pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
conda run -n flow2act-libero pip install -r requirements/eval_flow2act.txt
conda run -n flow2act-libero pip install -e third_party/libero --no-deps
conda run -n flow2act-libero pip install -e packages/openpi-client

git clone https://github.com/sylvestf/LIBERO-plus.git third_party/LIBERO-plus
git -C third_party/LIBERO-plus checkout 4976dc30028e805ff8094b55501d532c48fec182
conda create -n flow2act-plus python=3.10 -y
conda run -n flow2act-plus pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
conda run -n flow2act-plus pip install -r requirements/eval_flow2act.txt
conda run -n flow2act-plus pip install -e third_party/LIBERO-plus --no-deps
conda run -n flow2act-plus pip install -e packages/openpi-client
```

Prepare scene assets using the official benchmark instructions; LIBERO-Plus assets are available at [Sylvest/LIBERO-plus](https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/main).

### 4.3 Evaluation

Evaluate all four suites on eight GPUs, using a new output directory:

```bash
CHECKPOINT="/path/to/openpi"
EVAL_OUTPUT="results/eval/Flow2Act/openpi"
SIM_ENV_ROOT="$(conda info --base)/envs"
mkdir -p "$EVAL_OUTPUT"
set -o pipefail
.venv/bin/python -u scripts/eval_libero_family_flow2act.py \
  --checkpoint "$CHECKPOINT" --output-dir "$EVAL_OUTPUT" \
  --libero-python "$SIM_ENV_ROOT/flow2act-libero/bin/python" \
  --plus-python "$SIM_ENV_ROOT/flow2act-plus/bin/python" \
  --libero-root third_party/libero --plus-root third_party/LIBERO-plus \
  2>&1 | tee -a "$EVAL_OUTPUT/log.log"
```
