# Fixed candidate pools

Each command trains one candidate with one seed and writes validation and
held-out prediction archives. The checkout does not contain data or weights.
Use the specified data revisions and matching pinned local weight snapshot.

## Vision

    python experiments/pools/vision.py \
      --task dtd --backbone siglip2_b --recipe R1_lora8_5e4 --seed 0 \
      --weight-file WEIGHTS.safetensors --dataset-cache DATA_CACHE \
      --output outputs/vision

The full grid is ten tasks, six backbones, four recipes and seeds 0, 1 and 2.
The default is 20 epochs, with loss, error and separate validation/test logits
saved for each epoch. The task repositories and class-stratified split sizes
are defined in the script. For a smoke run, choose one cell and pass --epochs 1.
The paper ran on four RTX 5880 Ada GPUs; the 240-cell seed grids took roughly
ten hours each.

## Language

    python experiments/pools/language.py \
      --task sciq --model HuggingFaceTB/SmolLM3-3B --seed 0 --lr 5e-5 --rank 8 \
      --snapshot LOCAL_SNAPSHOT --splits FROZEN_TASK_SPLITS --output outputs/language/cell

The full grid uses six tasks, four backbones, four learning rate/rank
combinations, and seeds 0, 1 and 2. Use one input directory per task containing
train.jsonl, val.jsonl, and test.jsonl in the fixed example order. Each example
has the fields id, group, question, choices, and answer (zero-based).
The default is 512 optimizer steps, cosine decay, and evaluations every 32
steps. The zero-shot step is recorded separately from the sixteen trained
checkpoints. The models' pinned revisions are listed in the script. For a
smoke run pass --updates 1. This line ran on RTX 5880 Ada GPUs.

## Runtime

Install the dependencies listed in requirements.txt and matching CUDA-enabled
PyTorch and torchvision builds. For an offline environment, set
HF_HUB_OFFLINE=1 and HF_DATASETS_OFFLINE=1 and point to the existing cache and
local model snapshots. The runners do not choose a GPU on your behalf; for
example, use CUDA_VISIBLE_DEVICES to restrict the process.
