# Sequential search

Use the training environment in [the pool instructions](../pools/README.md)
and install the pinned search libraries with `pip install -e '.[smac,optuna]'`.
Pass local inputs from [the asset registry](../assets/README.md). Run one cell
per invocation and choose its GPU with `CUDA_VISIBLE_DEVICES`.

## Vision

    python experiments/search/vision_search.py --task dtd --backbone siglip2_b \
      --seed 0 --proposer smac_rf --monitor cal_Brier --data DATA/dtd \
      --weights MODEL.safetensors --out outputs/vision-cell

Cross three tasks (DTD, DermaMNIST, EuroSAT), two backbones, seeds 0 to 2,
three proposers (`smac_rf`, `random_sh`, `optuna_tpe`), and five monitoring
scores as listed in `--help`. The 126 historically run cells use `--legacy`
(all three uncalibrated monitors on DTD; SMAC and random SH only for the
other two tasks). Run the other 144 cells without that flag. Every cell
uses a 400 candidate-epoch budget. `--smoke-rungs 1` trains a single real
rung using the same cosine horizon. Supply `--scratch` to put temporary
states on a separate volume. `runs.csv` is the search history and `summary.json`
contains returns; current runs also retain the logits per reported rung.
The reported grid used RTX 4090 D GPUs; complete cells typically took about
an hour with two concurrent processes per card.

## Multiple-choice language models

    python experiments/search/language_search.py --model Qwen/Qwen3-4B \
      --task arc_challenge --seed 0 --monitor cal_brier --snapshot MODEL_DIR \
      --splits DATA --out outputs/language-cell

Run both backbones, three tasks, seeds 0 to 2, and four monitors, for 72 cells.
The SMAC Hyperband schedule makes 64 reports and spends 9,984 scheduled
updates, with 10 attempts at the 512-update final rung. Extend each promoted
run from its original optimizer and scheduler state. The archive stores rung
predictions as gzip JSONL in addition to `runs.jsonl` and the search summary.
Use `--dry` to check the schedule without GPU or data, or `--smoke-rungs 1`
for the first real rung. The paper used RTX 5880 Ada and RTX 4090 D GPUs,
with the four monitors for a given backbone/task/seed on matching hardware.
MedQA cells on a single stream took roughly two to three hours.
