# Replay incumbent decisions on an existing search

    pip install -e '.[smac]'
    python experiments/hpo_replay/smac_incumbents.py \
      --reference LANGUAGE_SEARCH_SUMMARY.json --root LANGUAGE_SEARCH_ROOT \
      --out outputs/smac-incumbents

The CPU replay reconstructs SMAC 2.4.1's highest-observed-budget,
highest-budget, and any-budget incumbents from the same successful raw
log-loss trials. It also reproduces validation-error ties on the recorded
archives. Only the selection rules read validation scores; held-out scores
evaluate the resulting checkpoints.

Supply multiple --root flags for disjoint shards or --compact for an
existing reduction of a shard (one case with the configuration space and
recorded rungs per search). The command records per-history returns and the
paired aggregate intervals in `incumbent_and_ties.json`.

## Eight-library benchmark replay

Obtain `data_2k_lw.zip` from [the LCBench authors' Figshare release](https://doi.org/10.6084/m9.figshare.11662422.v1)
(CC BY 4.0) and `transnas-bench_v10141024.pth` from the [TransNAS-Bench-101
authors](https://github.com/yawen-d/TransNASBench) (MIT repository; see the
upstream data terms). Convert the archives without executing their code:

    python experiments/hpo_replay/lcbench.py data_2k_lw.zip archives/lcbench
    python experiments/hpo_replay/transnas.py transnas-bench_v10141024.pth archives/transnas

Install `torch` with support for `torch.load(weights_only=True)` for the
TransNAS conversion. The replay uses Python environments with the following
versions. Keep libraries with conflicting dependencies in separate venvs.

| Replay library | Dependency pin |
|---|---|
| SMAC | `smac==2.4.1`, `ConfigSpace==1.2.2` |
| Optuna | `optuna==5.1.0` |
| Ray Tune | `ray[tune]==2.60.1` |
| Syne Tune | `syne-tune==0.16.0` |
| HpBandSter | `hpbandster==0.7.4` |
| DEHB | `dehb==0.1.2` |
| NePS | `neural-pipeline-search==0.17.0` |
| Ax | `ax-platform==1.3.1` |

    python experiments/hpo_replay/benchmark_replay.py --lcbench-root archives/lcbench \
      --transnas-root archives/transnas --out outputs/library-replay --workers 8 \
      --python ray=RAY_VENV/bin/python --python neps=NEPS_VENV/bin/python \
      --python ax=AX_VENV/bin/python

Omitted library assignments use the invoking Python. The fixed schedule gives
the same reached states to each library; the audit checks the native return
from those states. The full CPU replay covers 35 LCBench tasks and seven
TransNAS tasks (672 cells). It records unavailable accuracy fields explicitly.
Use `--smoke` for a reduced archive. An interrupted run resumes from existing
cell outputs in the same directory.
