"""Re-score archived validation predictions and compare checkpoint identities."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from recovering_accuracy import Checkpoint, Scores, score_predictions
from recovering_accuracy.selection import ScoredCheckpoint, choose

from archive_scores import language_scores, vision_scores

VISION = dict(raw_NLL="raw_nll", val_error="val_error", raw_Brier="raw_brier",
              cal_NLL="cal_nll", cal_Brier="cal_brier")
LANGUAGE = dict(raw_nll="raw_nll", val_err_pp="val_error", raw_brier="raw_brier",
                cal_nll="cal_nll", cal_brier="cal_brier")


def analyze_scope(scored, expected, rules, *, budget, before, key, scope, domain):
    old_score_key = "val_wrong" if domain == "vision" else "val_err_pp"
    raw_brier = "raw_Brier" if domain == "vision" else "raw_brier"
    ordered = sorted(scored, key=lambda r: (-r[budget], r["config_id"])) if domain == "vision" else scored

    def original_key(row, rule):
        if rule == raw_brier:
            return row[rule], row["config_id"], row[budget]
        return row[old_score_key if rules[rule] == "val_error" else rule], -row[budget], row["config_id"]

    config_order = {config: i for i, config in enumerate(sorted({r["config_id"] for r in ordered}))}
    public_rows = [ScoredCheckpoint(
        Checkpoint(config_order[r["config_id"]], r[budget], scope != "all_evaluated", Path(str(r[key]))),
        r.get("public_scores") or Scores(**{alias: r[rule] for rule, alias in rules.items()})) for r in ordered]
    results = []
    for rule, alias in rules.items():
        saved = before(expected[rule])
        archived = min(ordered, key=lambda r: original_key(r, rule))[key]
        public = str(choose(public_rows, rule=alias).predictions)
        results.append((scope, rule, str(saved), str(archived), str(public)))
    return results


def score_language(job):
    path, reference, public = job
    rows = []
    expected_support = None
    for line in (path/"runs.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["status"] != "ok":
            continue
        with gzip.open(path/row["artifact"]/"predictions.jsonl.gz", "rt") as stream:
            val = [json.loads(s) for s in stream]
        support = [(r["id"], r["gold"], len(r["option_logprobs"])) for r in val]
        if any(r["split"] != "val" or r["step"] != row["budget"] for r in val):
            raise ValueError(f"Wrong split or step: {path}, rung {row['rung']}")
        if expected_support is None:
            expected_support = support
        elif expected_support != support:
            raise ValueError(f"Validation support changed in {path}")
        options = [r["option_logprobs"] for r in val]
        labels = [r["gold"] for r in val]
        scores = language_scores(options, labels)
        if public:
            logits = np.full((len(options), max(map(len, options))), -np.inf)
            for i, choices in enumerate(options):
                logits[i, :len(choices)] = choices
            scores["public_scores"] = score_predictions(logits, labels)
        rows.append(dict(row, **scores))
    results = []
    for scope in ("all_evaluated", "cap_only"):
        report = reference[scope]
        if report is None:
            continue
        eligible = rows if scope == "all_evaluated" else [r for r in rows if r["budget"] == 512]
        results += analyze_scope(eligible, report["picks"], LANGUAGE, budget="budget",
                                 before=lambda r:r["rung"], key="rung", scope=scope, domain="language")
    return reference["cell"], len(rows), results


def vision_arrays(path, cache, rows):
    if cache:
        with np.load(cache, allow_pickle=False) as pack:
            if pack["checkpoints"].tolist() != [r["checkpoint"] for r in rows]:
                raise ValueError(f"Checkpoint order differs: {cache}")
            yield from ((z, pack["val_labels"]) for z in pack["val_logits"])
    else:
        for row in rows:
            with np.load(path/"logits"/row["checkpoint"].replace(".pt", ".npz"), allow_pickle=False) as pack:
                yield pack["val_logits"], pack["val_labels"]


def score_vision(job):
    import torch

    torch.set_num_threads(1)
    path, cache, reference, public = job
    with (path/"runs.csv").open(newline="") as stream:
        observed = [dict(r, ceil_epoch=int(r["ceil_epoch"]), requested_budget=float(r["requested_budget"]))
                    for r in csv.DictReader(stream) if r["status"] == "ok"]
    if len(observed) != reference["rungs"]:
        raise ValueError(f"Unexpected rung count for {path}")
    rows = []
    for r, (z, y) in zip(observed, vision_arrays(path, cache, observed), strict=True):
        scored = dict(r, **vision_scores(z, y))
        if public:
            scored["public_scores"] = score_predictions(z, y)
        rows.append(scored)
    results = []
    for scope, report in reference["archive"].items():
        eligible = rows if scope == "all_evaluated" else [r for r in rows if r["requested_budget"] == 20]
        results += analyze_scope(eligible, report["returns"], VISION, budget="ceil_epoch",
                                 before=lambda r:r["checkpoint"], key="checkpoint", scope=scope, domain="vision")
    return str(reference["cell"]), len(rows), results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=("vision", "language"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--root", type=Path, action="append", required=True)
    parser.add_argument("--legacy-root", type=Path)
    parser.add_argument("--legacy-logits", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--public-scores", action="store_true",
                        help="Also re-score using the public library, not just its tie convention.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ref = json.loads(args.reference.read_text())
    if args.domain == "language":
        jobs = [(root/r["cell"], r, args.public_scores) for r in ref["results"] for root in args.root
                if (root/r["cell"]/"runs.jsonl").is_file()]
        score = score_language
    else:
        if len(args.root) != 1 or args.legacy_root is None or args.legacy_logits is None:
            parser.error("vision requires --root, --legacy-root, and --legacy-logits")
        jobs = [(args.legacy_root/r["source"], args.legacy_logits/(r["source"]+".npz"), r, args.public_scores)
                if r["legacy"] else (args.root[0]/r["source"], None, r, args.public_scores) for r in ref["histories"]]
        score = score_vision
    if not jobs:
        parser.error("no input histories found")
    seen = set()
    record = dict(histories=len(jobs), checkpoints=0, comparisons=0, archived_mismatches=[],
                  public_scores=args.public_scores, public_differences=[])
    with ProcessPoolExecutor(args.workers) as pool:
        for cell, n, results in pool.map(score, jobs):
            if cell in seen:
                raise ValueError(f"History appears twice: {cell}")
            seen.add(cell)
            record["checkpoints"] += n
            for scope, rule, expected, archived, public in results:
                record["comparisons"] += 1
                if archived != expected:
                    record["archived_mismatches"].append([cell, scope, rule, expected, archived])
                if public != expected:
                    record["public_differences"].append([cell, scope, rule, expected, public])
    args.output.write_text(json.dumps(record, indent=2)+"\n")
    print(f"{record['histories']} histories, {record['comparisons']} return comparisons, "
          f"{len(record['archived_mismatches'])} archive mismatches, "
          f"{len(record['public_differences'])} public return differences")
    return bool(record["archived_mismatches"])


if __name__ == "__main__":
    raise SystemExit(main())
