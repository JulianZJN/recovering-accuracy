"""Rebuild the vision search rollup from complete history directories."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from archive_scores import split_folds, vision_scores
from search_stats import comparison, identity

MONITORS = ("raw_NLL", "val_error", "raw_Brier", "cal_NLL", "cal_Brier")


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with (path / "runs.csv").open(newline="") as f:
        return [dict(r, ceil_epoch=int(r["ceil_epoch"]), native_trial=int(r["native_trial"]),
                     requested_budget=float(r["requested_budget"]))
                for r in csv.DictReader(f) if r["status"] == "ok"]


def state_arrays(path, legacy, observations):
    if legacy:
        with np.load(legacy, allow_pickle=False) as pack:
            if pack["checkpoints"].tolist() != [r["checkpoint"] for r in observations]:
                raise ValueError(f"checkpoint order differs: {legacy}")
            yv, yt = pack["val_labels"], pack["test_labels"]
            yield from ((zv, yv, zt, yt)
                        for zv, zt in zip(pack["val_logits"], pack["test_logits"], strict=True))
    else:
        for r in observations:
            f = path / "logits" / r["checkpoint"].replace(".pt", ".npz")
            with np.load(f, allow_pickle=False) as pack:
                yield tuple(pack[k] for k in ("val_logits", "val_labels", "test_logits", "test_labels"))


def scored_cell(path, legacy, canonical_test):
    summary = read(path / "summary.json")
    if summary["status"] != "complete":
        raise ValueError(f"{path}: not a complete history")
    recorded = rows(path)
    if len(recorded) != summary["rungs"]:
        raise ValueError(f"{path}: successful rung count differs from summary")
    wrong, scored, folds = [], [], None
    for r, (zv, yv, zt, yt) in zip(recorded, state_arrays(path, legacy, recorded), strict=True):
        if zt.dtype != np.float32 or not np.isfinite(zt).all():
            raise ValueError(f"{path}/{r['checkpoint']}: invalid TEST logits")
        task = summary["cell"]["dataset"]
        if not np.array_equal(yt, canonical_test.setdefault(task, yt)):
            raise ValueError(f"{path}: test labels differ within task")
        if folds is None:
            folds = np.asarray(split_folds(yt))
        wrong.append(zt.argmax(1) != yt)
        scored.append(dict(r, **vision_scores(zv, yv)))
    native = (summary["selections"]["native_return"]["row"]["checkpoint"] if legacy
              else summary["picks"]["native"])
    return summary, scored, np.stack(wrong), folds, native


def oracle_stats(wrong, folds):
    candidates = wrong.mean(axis=1)
    def pick_then_score(half):
        given = folds == half
        chosen = int(np.argmin(wrong[:, given].mean(axis=1)))
        return chosen, int(wrong[chosen, ~given].sum()), int((~given).sum())
    a, aw, an = pick_then_score(0)
    b, bw, bn = pick_then_score(1)
    return dict(empirical_oracle_pp=float(100*candidates.min()),
                split_test_oracle_pp=100*(aw+bw)/(an+bn),
                split_test_choice_indices=[a, b])


def analyze(path, legacy, canonical_test):
    summary, scored, wrong, folds, native = scored_cell(path, legacy, canonical_test)
    meta = dict(summary["cell"])
    meta["monitor"] = identity(meta)[-1]
    sections = {}
    for scope, ix in (("all_evaluated", list(range(len(scored)))),
                      ("final_only", [i for i, r in enumerate(scored) if r["requested_budget"] == 20])):
        if not ix:
            raise ValueError(f"{path}: missing final checkpoint")
        order = sorted(ix, key=lambda i: (-scored[i]["ceil_epoch"], scored[i]["config_id"]))
        chosen = pick_rules([scored[i] for i in order])
        positions = {scored[i]["checkpoint"]: i for i in order}
        if native in positions:
            chosen["native"] = native
        oracle = oracle_stats(wrong[order], folds)
        oracle["split_test_checkpoints"] = [scored[order[j]]["checkpoint"]
                                            for j in oracle.pop("split_test_choice_indices")]
        returns = {}
        for rule, key in chosen.items():
            i = positions[key]
            r = scored[i]
            e = float(wrong[i].mean()*100)
            returns[rule] = dict(checkpoint=key, epoch=r["ceil_epoch"],
                                 lr=json.loads(r["config"])["lr"], test_error_pp=e,
                                 empirical_regret_pp=e-oracle["empirical_oracle_pp"],
                                 gap_to_split_test_oracle_pp=e-oracle["split_test_oracle_pp"])
        sections[scope] = dict(n=len(ix), **oracle, returns=returns)
    return dict(cell=meta, source=path.name, legacy=bool(legacy), rungs=len(scored),
                epochs=summary["actual_epochs"], archive=sections)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--current", type=Path, required=True)
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--legacy-logits", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    truth = {}
    cells = []
    original = sorted(p for p in a.old.glob("cell_*") if (p/"summary.json").is_file()
                      and (a.legacy_logits/(p.name+".npz")).is_file())
    current = sorted(p for p in a.current.glob("cell_*") if (p/"summary.json").is_file())
    if (len(original), len(current)) != (126, 144):
        raise ValueError("Expected 126 legacy and 144 newer histories.")
    for path in original:
        cells.append(analyze(path, a.legacy_logits/(path.name+".npz"), truth))
    for path in current:
        cells.append(analyze(path, None, truth))
    paired = defaultdict(dict)
    for s in cells:
        key = identity(s["cell"])
        if key[-1] in paired[key[:-1]]:
            raise ValueError(f"duplicate history {key}")
        paired[key[:-1]][key[-1]] = s
    if len(paired) != 54 or any(set(block) != set(MONITORS) for block in paired.values()):
        raise ValueError("not a rectangular 54-by-5 archive")
    comparisons = {}
    def val(b, monitor, rule, scope="all_evaluated"):
        return b[monitor]["archive"][scope]["returns"][rule]["test_error_pp"]
    for rule in ("cal_Brier", "val_error"):
        for target in ("cal_Brier", "cal_NLL", "val_error"):
            comparisons[f"raw_NLL_archive_{rule}_vs_online_{target}"] = comparison(
                paired, lambda b: val(b, "raw_NLL", rule), lambda b: val(b, target, "native"))
    for scope in ("all_evaluated", "final_only"):
        for metric in ("empirical_oracle_pp", "split_test_oracle_pp"):
            comparisons[f"{scope}_{metric}_raw_NLL_vs_val_error"] = comparison(
                paired, lambda b:b["raw_NLL"]["archive"][scope][metric],
                lambda b:b["val_error"]["archive"][scope][metric])
    out = a.out
    part = out.with_suffix(".part")
    part.write_text(json.dumps(dict(histories=cells, comparisons=comparisons), indent=2, allow_nan=False)+"\n")
    part.replace(out)
    print(out)


def pick_rules(rows):
    return {rule: min(rows, key=lambda r: (
        r["val_wrong"] if rule == "val_error" else r[rule],
        r["config_id"] if rule == "raw_Brier" else -r["ceil_epoch"],
        r["ceil_epoch"] if rule == "raw_Brier" else r["config_id"],
    ))["checkpoint"] for rule in MONITORS}


if __name__ == "__main__":
    main()
