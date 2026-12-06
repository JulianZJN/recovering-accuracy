# Rebuild the paper tables and figures

Install the optional analysis dependency from the root:

    pip install -e '.[analysis]'

Use the frozen summary and pool-analysis directories as inputs. They are
not distributed in this repository. The output directory is separate:

    python experiments/analysis/search_tables.py \
      --search-summaries SEARCH_SUMMARIES --pool-analyses POOL_ANALYSES --output outputs/paper
    python experiments/analysis/appendix_tables.py \
      --pool-analyses POOL_ANALYSES --output outputs/paper
    MPLBACKEND=Agg python experiments/analysis/figures.py \
      --search-summaries SEARCH_SUMMARIES --pool-analyses POOL_ANALYSES --output outputs/paper

The expected paths and data contracts are:

| Input | Contents |
|---|---|
| Search summaries | Vision and language search summaries (all 270 and 72 histories, respectively), with native and offline returns; the vision score-divergence rollup; validation-size summary and compact formatted report. |
| Search diagnostics | Scope-specific validation error, language winner replay and storage figures, and validation-error tie and SMAC incumbent summaries. |
| Pool analyses | Model and training-condition aggregates; score and mixture comparisons; composition and score-divergence summaries; CIFAR-100 regime and frozen-scale results; successive-halving replays and proposal series. |

The search summary directory contains `vision_searches.json`,
`language_searches.json`, `vision_tail_comparison.json`, `validation_size.json`,
`validation_size.md`, `scope_validation_error.json`, `winner_retraining.json`,
and `incumbent_and_ties.json`. Reduction commands below produce the inputs.

Input filenames are specified next to each load in the scripts. All data
are read from the two supplied directories and no dependency downloads datasets.
The paired intervals are computed on the same model-task or
backbone-task-proposer clusters as the experiments; the fixed-pool tables use
the task-bootstrap intervals recorded in the pool analyses.

## Check returned checkpoint identities

Use compare_returns.py with the original validation prediction archives and the
corresponding result index, not just the reported aggregate test errors:

    python experiments/analysis/compare_returns.py language \
      --reference SEARCH_RESULTS.json --root LANGUAGE_SEARCH_ROOT \
      --workers 4 --output outputs/language-return-check.json

Use domain vision and add --legacy-root and --legacy-logits for the early
vision histories. This check retains the original arithmetic and experiment
tie conventions. It also reports how many checkpoint identities instead
change under the public tie convention on the same scores. Pass --public-scores
to compute the public scores from the same predictions as well.

## Analyze raw predictions

    python experiments/analysis/vision_rollup.py --old ORIGINAL_HISTORIES \
      --current NEWER_HISTORIES --legacy-logits ORIGINAL_LOGITS \
      --out outputs/vision_searches.json
    python experiments/analysis/vision_tail.py --old ORIGINAL_HISTORIES \
      --current NEWER_HISTORIES --legacy-logits ORIGINAL_LOGITS \
      --reference outputs/vision_searches.json --out outputs

The rollup reads both validation and held-out vision logits. The tail
comparison uses only validation logits, with fixed winners and trimming
sets. The original logits are one packed file per history; newer logits
are one file per reported rung.

    python experiments/analysis/language_rollup.py \
      --archive 'RTX 4090 D=LANGUAGE_SEARCH_ROOT' --output outputs/language_searches.json

The language archive root uses `seedN/{qwen,phi}-TASK-MONITOR` directories.
Each directory contains the search summary, initial design, rung log and
per-rung predictions. For experiments on separate machines, use `--partial`
on each and merge disjoint `--shard` files. The hardware labels track whether
all four arms of a paired block were run on the same hardware.

    python experiments/analysis/validation_size.py VISION_POOL_ROOT \
      LANGUAGE_POOL_ROOT LANGUAGE_SPLITS_ROOT outputs --workers 8

The validation-size analysis reads the outputs of both fixed-pool runners.
LANGUAGE_SPLITS_ROOT is a directory with one split directory per task. The
analysis reconstructs example identities and checkpoint ordering before
scoring fixed-size validation subsets and split-swapped held-out cohorts.

`pool_scores.py` scores the recorded validation and held-out fixed-pool
predictions with the original checkpoint and configuration support.
Vision reducers discover `.done.json` and `.logits.npz` artifacts recursively
under a root containing only the designated fixed-pool grid (not pilot runs).
The language score reducers take `candidate_score_archive.json` and a
`candidates/` directory with one prediction archive per training run.
`pool_summaries.py` reduces the per-panel results to the common table/figure
inputs. `brier_ref.py` and `brier_ref_summary.py` use fixed selected-state
identities to compare the two-calibration-by-two-score combinations and
their tail contributions. Run `--help` for each input path. Temperature
fits read only validation rows; held-out predictions are evaluated after
the choices have been recorded.

`vision_pool_design.py` rebuilds the calibrated score matrix and matched
homogeneous and heterogeneous pools; `export_states.py` writes per-state
score tables for `crossed_replay.py`, `one_shot.py`, `plot_inputs.py`, and
`brier_ref.py`. The historical crossed replay takes the recorded language
rung supports instead of running a new scheduler. `common_return.py` uses
validation logits to freeze the picks in matched search histories, then
joins the saved held-out outcomes in a separate stage.
Use `scope_ties.py` for validation-error returns in restricted pools and
`replay_storage.py` to summarize matched-hardware winner retraining and storage
measurements. `pair_transfer.py` reports the paired held-out score comparison;
it uses `pandas` from the analysis environment and does not resample examples.
`language_pool_design.py`, `certificate_tables.py`, and `paired_return_numbers.py`
rebuild the remaining supplementary summaries from the recorded inputs.

    python experiments/analysis/scale_probe.py VISION_POOL_ROOT outputs/probe --workers 8

`bridge_mechanisms.py` converts the completed CIFAR and weight-decay
summaries, final economy and low-validation CSVs, and the recorded
proposal summaries into paper-generator inputs. Keep these outputs separate
from the original records so the raw-to-table comparison can be repeated.
