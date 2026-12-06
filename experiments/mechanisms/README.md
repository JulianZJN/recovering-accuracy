# Training regime experiments

Use the same runtime and frozen checkpoints as the [vision pool](../pools/README.md).
The CIFAR-100 regime comparison and the matched objective and weight-decay
experiments use their original train/validation/test selection and store the
chosen evaluation states separately from the training curves.

    python experiments/mechanisms/train.py scale --data DATA/cifar100 \
      --split SPLITS/cifar100.json --weights MODEL.safetensors \
      --model siglip2_b --recipe full --seed 0 --n 2000 --out outputs/cifar
    python experiments/mechanisms/train.py wd --task dtd --data DATA/dtd \
      --split SPLITS --weights MODEL.safetensors --model siglip2_b --seed 0 \
      --recipe full --wd 0.3 --out outputs/wd
    python experiments/mechanisms/train.py smoothing --task dtd --data DATA/dtd \
      --split SPLITS --weights MODEL.safetensors --model siglip2_b --seed 0 \
      --recipe full --arm LS_0.1 --out outputs/ls

`SPLITS` is an index receipt directory, with one `<task>.json` containing
`splits.train`, `splits.val`, and `splits.test`, each with `size` and
`indices_sha256` (SHA-256 of little-endian int64 row indices). CIFAR accepts
either the pinned DatasetDict or the matching cached train/test Arrow files.
Use `--n 45000 --matched-steps` for the single-pass, equal-update CIFAR arm;
omit `--matched-steps` for the prolonged regime. The WD perturbations are
0, 0.1, and 0.3; the matched controls retain the original recipe WD (0.05
for full fine-tuning, 0.01 for LoRA). WD and scale runs write `mechanism_result.json`.
For label smoothing on the fixed candidate grid instead of the matched
intervention, use `pools/vision.py --label-smoothing 0.1` with the original
fixed-pool arguments. `--smoke` shortens the mechanism run. Training is CUDA;
the corresponding raw-record reductions under `analysis/` use CPU only.
