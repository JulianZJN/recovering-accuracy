# Recovering Accuracy from Completed Fine-Tuning Searches

**A finished hyperparameter search may already hold a better model than the one it returned.** Multi-fidelity searches such as Hyperband evaluate dozens of fine-tuned checkpoints on the validation set and then return one of them by a fixed convention. Across 270 vision and 72 multiple-choice language searches, re-selecting among all evaluated checkpoints by the Brier score after temperature scaling lowered the mean test error of the searches guided by raw validation log-loss from 13.01% to 11.32% in vision and from 23.22% to 22.01% in language. This reaches the accuracy of fresh searches guided by that score. Re-selection reads only the validation predictions that the search already computed, and it needs no further training when the weights were kept.

<sub>[Use it on your search](#use-it-on-your-search) &nbsp;&nbsp;&nbsp; [Choosing a rule](#choosing-a-rule) &nbsp;&nbsp;&nbsp; [Try it on CPU](#try-it-on-cpu) &nbsp;&nbsp;&nbsp; [Reproduce the paper](#reproduce-the-paper) &nbsp;&nbsp;&nbsp; [Citation](#citation)</sub>

<img src="assets/readme/overview.png" width="100%" alt="Left: test error of the 35 checkpoints evaluated by one successive-halving search on DTD, with the checkpoint each return rule picks: raw log-loss 19.7%, final survivors 17.7%, calibrated log-loss 17.2%, calibrated Brier 16.0%. Right: change in mean test error relative to the native return of searches guided by raw log-loss, for re-selection by the calibrated Brier score and for fresh searches guided by it, on three vision and three language benchmarks. Vision mean 13.01% to 11.32%, language mean 23.22% to 22.01%.">

<sub>**(a)** Replay of a successive-halving search over 24 fine-tuned candidates on DTD, pruned by raw validation log-loss. Gray dots are its 35 evaluated checkpoints, and colored dots mark the checkpoint each return rule picks from the same archive. **(b)** Change in mean test error relative to the native return of searches guided by raw log-loss, for re-selection by the calibrated Brier score (bars) and for fresh searches guided online by that score (diamonds), over 54 matched vision pairs and 18 language pairs.</sub>

This repository contains `recovering_accuracy`, a small package that re-selects a checkpoint from a finished search, and the code behind every experiment, table and figure of the paper. It contains no data, predictions or model weights.

## Use it on your search

Install with Python 3.10 or newer. The package needs only NumPy and SciPy.

```bash
pip install git+https://github.com/JulianZJN/recovering-accuracy.git
```

While the search runs, save the validation logits of every checkpoint it evaluates, and keep the weights when they are cheap to store, as adapter weights are. Then list the checkpoints in a manifest:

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

The command prints the returned checkpoint and five validation scores for every checkpoint. By default it applies the re-selection of the paper, the calibrated Brier score over all evaluated checkpoints. `--rule` (`raw_nll`, `raw_brier`, `val_error`, `cal_nll`, `cal_brier`) and `--scope` (`all_evaluated`, `final_rung`) choose other rules. The same call from Python:

```python
from recovering_accuracy import select
from recovering_accuracy.adapters import from_manifest

result = select(from_manifest("manifest.json"), rule="cal_brier", scope="all_evaluated")
print(result.winner)
```

SMAC and Optuna record which configurations and budgets were evaluated but not their predictions. `from_smac` and `from_optuna` in `recovering_accuracy.adapters` join your saved prediction files to a SMAC3 run history or an Optuna study. For checkpoints saved by the Hugging Face Trainer, see the [Trainer walkthrough](examples/hf_trainer.md). Without stored weights, the validation predictions, the logged configuration and its seed are enough to retrain the selected checkpoint once for deployment.

The scores follow Appendix A of the paper. A calibrated score fits one inverse temperature in [0.05, 20] by log-loss on one class-stratified half of the validation set, scores the other half at that temperature, and averages the two directions. Ties in a proper score go to the earlier checkpoint, ties in validation error go to the later one, and any remaining tie goes to the lower configuration index. Selection reads validation predictions only.

## Choosing a rule

Section 4 of the paper compares the rules on fixed candidate pools and on the search archives. In short:

- The calibrated Brier score over all evaluated checkpoints recovered accuracy in both search suites, at the cost of two one-parameter fits per checkpoint.
- When accuracy keeps improving until the end of training, validation error among final checkpoints does as well.
- On very small validation sets, around 100 examples, validation error avoids the noise of fitting temperatures.
- When only scalar validation logs were kept, validation error among all checkpoints recovers most of the vision gap.
- When the downstream use values held-out log-likelihood, for example when probabilities feed another probabilistic stage, calibrated log-loss is the natural choice.

## Try it on CPU

```bash
git clone https://github.com/JulianZJN/recovering-accuracy.git
cd recovering-accuracy
pip install -e '.[examples]'
python examples/digits.py outputs/digits
recovering-accuracy select outputs/digits/manifest.json
```

The example runs a small successive-halving search over linear classifiers on the digits data bundled with scikit-learn, saves the validation logits of every checkpoint and shows which checkpoint each rule returns from the same archive. It needs no download. It shows the workflow only. On a problem this small the rules can all agree; they part ways when fine-tuning inflates the confidence of the models, as studied in the paper.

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
