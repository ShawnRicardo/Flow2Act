# Run Flow2Act on LIBERO (Simulation)

> This example trains **Flow2Act** on **LIBERO** and evaluates it on **LIBERO** and **LIBERO-Plus**.<br>
> We use **Isaac GR00T N1.7** as the base model.

Use `Flow2Act-gr00t/` as the root directory for all steps below.

```bash
cd ./Flow2Act-gr00t
```

## 1. Environmental Setup

### 1.1 Policy Environment

Use Linux with NVIDIA GPUs, Python 3.12, and FFmpeg 4–7:

```bash
sudo apt-get install -y ffmpeg
pip install uv
uv sync --frozen --extra dev --python 3.12
source scripts/activate_gr00t.sh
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
Prepare the complete [GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B) and
[Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B) checkpoints locally before training.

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
  GR00T-N1.7-3B/
  Cosmos-Reason2-2B/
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

This creates `checkpoints/da3_flow2act/da3_anyview_giant_track4world_flow2act.safetensors`
and `data/libero4mix_motion3d_flow2act/`, including 2D/3D targets and validity masks.

## 3. Training

```bash
GLOBAL_BATCH_SIZE=256 GRADIENT_ACCUMULATION_STEPS=1 \
NNODES=1 NPROC_PER_NODE=8 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
MAX_STEPS=30000 SAVE_STEPS=5000 \
bash train_scripts/train_flow2act_libero.sh
```

## 4. Inference and Evaluation

### 4.1 Policy Inference

Download the released checkpoint (`gr00t/`) from [Hugging Face](https://huggingface.co/ShawnRicardo/Flow2Act-HF/tree/main/gr00t) or [ModelScope](https://modelscope.cn/models/ShawnRicardo/Flow2Act-MS/files). Keep the full directory, including its processor configuration and normalization statistics:

```bash
source scripts/activate_gr00t.sh
python -m gr00t_flow2act.serve \
  --model-path /path/to/gr00t \
  --device cuda:0 --host 127.0.0.1 --port 5555
```

### 4.2 Simulator Setup

Set up [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), then install [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) and its [scene assets](https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/main) following the official instructions:

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git external_dependencies/LIBERO
bash gr00t/eval/sim/LIBERO/setup_libero.sh
git clone https://github.com/sylvestf/LIBERO-plus.git external_dependencies/LIBERO-plus
PLUS_PYTHON="/path/to/libero-plus-env/bin/python"
"$PLUS_PYTHON" -m pip install msgpack msgpack-numpy pyzmq
```

### 4.3 Evaluation

Use the LIBERO Python created above and your LIBERO-Plus environment to evaluate all four suites:

```bash
source scripts/activate_gr00t.sh
CHECKPOINT="/path/to/gr00t" \
OUTPUT_DIR="results/eval/Flow2Act/gr00t" \
LIBERO_PYTHON="$PWD/gr00t/eval/sim/LIBERO/libero_uv/.venv/bin/python" \
PLUS_PYTHON="$PLUS_PYTHON" \
GPU_IDS=0,1,2,3 \
bash scripts/evaluate_flow2act.sh
```
