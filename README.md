# Recovering Accuracy

Re-select a checkpoint from a completed search using saved validation logits.
The tool returns one checkpoint and the scores of every supplied checkpoint.
It does not train models or read test results.

## Install and run

Python 3.10 or newer:

    pip install -e .
    recovering-accuracy select path/to/manifest.json --rule cal_brier --scope all_evaluated

The manifest is a JSON list with one object per checkpoint:

    [{"config_id": 0, "budget": 20, "is_final": true, "predictions": "0-20.npz"}]

Each NPZ file must have arrays named logits (examples by classes) and labels
(integer class IDs). Use the same validation examples, order, and class IDs across
checkpoints. Use -inf to mask unavailable options. Prediction paths are relative
to the manifest. Mark checkpoints on the final scheduled rung with is_final;
the final_rung scope uses those entries only.

The five rules are raw_nll, raw_brier, val_error, cal_nll, and cal_brier. For the
two calibrated rules, fit one inverse temperature by log-loss on each stratified
validation half, score the other half, and average the two directions. Proper
scores break ties toward the earlier checkpoint; validation error breaks ties
toward the later checkpoint. Both then use the smallest configuration index.
Scores are reported as fractions for error, nats for log-loss, and the summed
multiclass score for Brier.

The adapters module joins prediction files to SMAC run histories and Optuna
studies. Neither library's built-in metadata contains the predictions needed
for re-selection. See [the Trainer walkthrough](examples/hf_trainer.md)
for existing model checkpoints.

## CPU example

    pip install -e '.[examples]'
    python examples/digits.py outputs/digits
    recovering-accuracy select outputs/digits/manifest.json

The example trains a small successive-halving search on scikit-learn's bundled
digits dataset and reports the native return and the re-selected checkpoint. No
dataset download is required. This is an example, not a paper experiment.

See [paper analysis](experiments/analysis/README.md) for the table and figure
generators and their external inputs.
See [fixed candidate pools](experiments/pools/README.md) for the vision and
multiple-choice training entry points.
See [sequential search](experiments/search/README.md), [training regime
experiments](experiments/mechanisms/README.md), and [HPO library
replay](experiments/hpo_replay/README.md) for the other experiments. Their
[pinned external inputs](experiments/assets/README.md) are downloaded separately.

## Tests

    python -m unittest discover -s tests -v
