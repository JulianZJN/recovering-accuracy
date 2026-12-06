<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/hero-dark.svg">
  <img src="assets/readme/hero-light.svg" width="100%" alt="Recovering Accuracy from completed fine-tuning searches. One real successive-halving search over 24 fine-tuned candidates on DTD, pruned by raw validation log-loss, evaluated 35 checkpoints at epochs 5, 10 and 20. It returned a checkpoint with 17.7% test error. Re-selecting from the same archive by the calibrated Brier score returns a candidate the search pruned at epoch 10, with 16.0% test error.">
</picture>

**A finished hyperparameter search may already hold a better model than the one it returned.** A multi-fidelity search makes two decisions: an online monitor decides which candidates get more training, and a return rule picks the final model. When the result disappoints, one response is to improve the monitor and search again. Re-selecting among the checkpoints the search already evaluated gets about as far. Across 270 vision and 72 multiple-choice language searches, re-selection by the Brier score after temperature scaling lowered the mean test error of the searches guided by raw validation log-loss from **13.01% to 11.32%** in vision and from **23.22% to 22.01%** in language, as low as fresh searches guided by that score.

`recovering_accuracy` re-selects from the validation predictions a search saved. It needs only NumPy and SciPy, and when the weights were kept, it needs no further training.

<sub>[Results](#results) &nbsp;&nbsp;&nbsp; [Quick start](#quick-start) &nbsp;&nbsp;&nbsp; [Your HPO library](#use-it-with-your-hpo-library) &nbsp;&nbsp;&nbsp; [Choosing a rule](#choosing-a-rule) &nbsp;&nbsp;&nbsp; [Why it works](#why-the-returned-model-is-not-the-best-one) &nbsp;&nbsp;&nbsp; [Reproduce the paper](#reproduce-the-paper) &nbsp;&nbsp;&nbsp; [Citation](#citation)</sub>

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/recovery-dark.svg">
  <img src="assets/readme/recovery-light.svg" width="100%" alt="Mean test error of the model returned by searches guided by raw validation log-loss, then after re-selection from the same archive by the calibrated Brier score, and of a new search guided by that score. Vision, 54 searches: DermaMNIST 17.10% to 13.83%, new search 13.80%; DTD 19.60% to 17.76%, new search 17.44%; EuroSAT 2.32% to 2.38%, new search 2.41%; mean 13.01% to 11.32%, new search 11.22%. Language, 18 searches: ARC-Challenge 13.81% to 12.73%, new search 13.12%; OpenBookQA 13.74% to 12.26%, new search 12.77%; MedQA 42.10% to 41.04%, new search 42.42%; mean 23.22% to 22.01%, new search 22.77%.">
</picture>

<sub>Searches guided by raw validation log-loss: 54 in vision (3 benchmarks, 2 backbones, SMAC, Optuna TPE and random sampling, 3 seeds) and 18 in language (3 benchmarks, Qwen3-4B and Phi-4-mini-instruct, 3 seeds). Bars give the points of mean test error that re-selection recovers from each search's own archive, diamonds those of a new search guided by the calibrated Brier score.</sub>

Re-selection improves 37 of the 54 vision searches and worsens 6, and it improves all 18 language searches. In vision the recovery comes from changing the score, and it concentrates on DermaMNIST and DTD, while on EuroSAT every search already ends near 2.4%. In language most of it comes from returning intermediate checkpoints instead of final ones. The language searches kept no weights, so we retrained each re-selected checkpoint from its logged configuration and seed: the rebuilt models reach 22.05% mean test error, against 22.01% read from the stored predictions.

## Quick start

Install with Python 3.10 or newer:

```bash
pip install git+https://github.com/JulianZJN/recovering-accuracy.git
```

While your search runs, save the validation logits of every checkpoint it evaluates, and keep the weights when they are cheap to store, as adapter weights are. Then list the checkpoints in a manifest:

```json
[
  {"config_id": 0, "budget": 2,  "is_final": false, "predictions": "0-2.npz"},
  {"config_id": 0, "budget": 20, "is_final": true,  "predictions": "0-20.npz"},
  {"config_id": 1, "budget": 2,  "is_final": false, "predictions": "1-2.npz"}
]
```

Each NPZ file holds `logits` (examples by classes) and `labels` (integer class IDs) for the same validation examples in the same order. Mask unavailable answer options with `-inf`, and set `is_final` for the checkpoints on the final scheduled rung. Then run

```bash
recovering-accuracy select manifest.json
```

The command prints the checkpoint it returns and five validation scores for every checkpoint. By default it applies the re-selection of the paper, the calibrated Brier score over all evaluated checkpoints. The same call from Python:

```python
from recovering_accuracy import select
from recovering_accuracy.adapters import from_manifest

result = select(from_manifest("manifest.json"), rule="cal_brier", scope="all_evaluated")
print(result.winner)
```

## Use it with your HPO library

| Your search ran on | Read its checkpoints with |
|---|---|
| SMAC3 | `from_smac("runhistory.json", predictions, max_budget=...)` |
| Optuna | `from_optuna(study, predictions, max_budget=...)` |
| Hugging Face Trainer | `from_hf_trainer(...)`, see the [Trainer walkthrough](examples/hf_trainer.md) |
| Anything else | a manifest, as above |

SMAC and Optuna record which configurations and budgets were evaluated but not their predictions. The adapters in `recovering_accuracy.adapters` join a SMAC3 run history or an Optuna study to your saved prediction files, given as a mapping from `(config_id, budget)` to an NPZ path. Without stored weights, the validation predictions, the logged configuration and its seed are enough to retrain the selected checkpoint once for deployment.

## Choosing a rule

| `--rule` | Scores each checkpoint by |
|---|---|
| `cal_brier` (default) | the Brier score after temperature scaling |
| `cal_nll` | the log-loss after temperature scaling |
| `val_error` | the validation error |
| `raw_brier` | the Brier score of the raw probabilities |
| `raw_nll` | the log-loss of the raw probabilities, which most searches monitor |

`--scope all_evaluated` (the default) ranks every checkpoint the search evaluated, and `--scope final_rung` only those on its final rung. Section 4 of the paper compares the rules on fixed candidate pools and on the search archives:

- The calibrated Brier score over all evaluated checkpoints recovered accuracy in both search suites, at the cost of two one-parameter fits per checkpoint.
- When accuracy improves until the end of training, validation error among final checkpoints already suffices.
- On very small validation sets, around 100 examples, validation error avoids the noise of fitting temperatures.
- When only scalar validation logs were kept, validation error among all checkpoints recovers most of the vision gap.
- When the downstream use values held-out log-likelihood, as when probabilities feed another probabilistic stage, calibrated log-loss is the natural choice.

A calibrated score fits one inverse temperature in [0.05, 20] by log-loss on one class-stratified half of the validation set, scores the other half at that temperature, and averages the two directions. Ties in a proper score go to the earlier checkpoint, ties in validation error to the later one, and any remaining tie to the lower configuration index. Selection reads validation predictions only.

## Why the returned model is not the best one

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/readme/why-dark.svg">
  <img src="assets/readme/why-light.svg" width="100%" alt="One 20-epoch fine-tuning run, AIMv2-L with a rank-8 LoRA adapter on DTD. Raw validation log-loss is lowest at epoch 2 and then rises, while the log-loss at the best temperature keeps falling; the gap between them is confidence that a temperature alone would remove. Test error is 17.9% at epoch 2 and keeps falling to 16.0% at epoch 20.">
</picture>

<sub>A run from the search in the banner. At epoch 5 it had the lowest validation error of the 24 candidates but ranked ninth by raw log-loss, one place short of promotion, so the search pruned it.</sub>

Fine-tuning makes a model more confident as it trains, often faster than its predictions improve. Raw log-loss charges for that confidence and turns upward while accuracy is still rising, as in the run above. Across the paper's 720 vision runs it stops more than half of them earlier than the log-loss at the best temperature does, and a search guided by it prunes candidates that are still improving and returns early checkpoints with small logits. Repeating a small training set over many epochs makes this worse.

Temperature scaling removes the confidence scale by construction, but candidates still differ in how they make mistakes: one makes few errors, each of them confident, another more errors, mostly hesitant. A few confident errors lower the temperature fitted to the whole checkpoint, and log-loss registers this shift at first order while the Brier score responds only at second order. Section 3 of the paper derives both effects and tests them.

## Try it on CPU

```bash
git clone https://github.com/JulianZJN/recovering-accuracy.git
cd recovering-accuracy
pip install -e '.[examples]'
python examples/digits.py outputs/digits
recovering-accuracy select outputs/digits/manifest.json
```

The example runs a small successive-halving search over linear classifiers on the digits data bundled with scikit-learn, saves the validation logits of every checkpoint and shows which checkpoint each rule returns from the same archive. It needs no download and shows the workflow only: on a problem this small the rules can all agree, and they part ways when fine-tuning inflates the confidence of the models.

## Reproduce the paper

| Experiment | Code |
|---|---|
| Fixed candidate pools: 720 vision runs (10 tasks, 6 backbones, 4 recipes, 3 seeds) and 288 multiple-choice language runs (6 tasks, 4 models) | [experiments/pools](experiments/pools/README.md) |
| Multi-fidelity searches: 270 in vision with SMAC, Optuna TPE and random sampling, 72 in language with SMAC | [experiments/search](experiments/search/README.md) |
| Training regimes: CIFAR-100 repetition, label smoothing and weight decay | [experiments/mechanisms](experiments/mechanisms/README.md) |
| Return conventions of eight HPO libraries on LCBench and TransNAS-Bench-101, and SMAC incumbent modes | [experiments/hpo_replay](experiments/hpo_replay/README.md) |
| Every table and figure, rebuilt from the experiment outputs | [experiments/analysis](experiments/analysis/README.md) |

[experiments/assets](experiments/assets/README.md) fetches the datasets and pretrained weights from their original sources at pinned revisions and lists their licenses. The READMEs give the commands and the output formats that the analysis code reads, and the pool and search READMEs also give the hardware and run times of the paper. The training runs need CUDA GPUs; the replays and the analysis run on CPU.

To run the tests:

```bash
pip install -e '.[examples,analysis]'
python -m unittest discover -s tests -v
```

## Citation

```bibtex
@misc{zhu2026recovering,
  title  = {Recovering Accuracy from Completed Fine-Tuning Searches},
  author = {Zhu, Junning and Guo, Jianxiong},
  year   = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE). Datasets and pretrained models keep their own terms, listed in [experiments/assets](experiments/assets/README.md).
