"""Score the Prop. 1 mechanism on the finalized 270-cell archive using validation only."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from archive_scores import fit_beta_nll, split_folds
from search_stats import identity

CLASSES = {"dermamnist": 7, "dtd": 47, "eurosat": 10}


def read(path):
    return json.loads(path.read_text())


MONITORS = ("val_error", "raw_NLL")
RULES = ("cal_NLL", "cal_Brier")
TRIMS = (1, 2)
STEM = "vision_tail_comparison"
METHOD = (
    "Within each online VE or raw-NLL history, both rules rank all successful evaluated rungs "
    "by their mean out-of-fold validation score, breaking ties by later epoch then configuration ID. "
    "Both scores share each checkpoint's two NLL-fitted inverse temperatures; each prediction is "
    "scored using the temperature fitted on the other stratified validation fold.",
    "For different picks only, rank the common validation rows by descending max(cal_NLL loss "
    "of the NLL pick, cal_NLL loss of the Brier pick); break ties by archived row order (zero-based in JSON). "
    "Trim the same first max(1, round(n * percent / 100)) rows from both picks (round ties to even). "
    "The target is the two fixed picks' mean out-of-fold validation NLL on the remaining rows, "
    "not a new search or selector. Temperatures stay fixed; no test arrays are read.",
    "A strict reversal requires Brier-pick minus NLL-pick mean NLL to move from positive to "
    "negative. Full-score ties and post-trim ties are separate. Extreme wrong-example burden "
    "is the sum of out-of-fold NLL on removed rows that each pick misclassifies, in nats. "
    "Wrong labels come from raw argmax (temperature does not change the decision).",
)


def inspect_history(key, path, legacy):
    manifest = read(path / "manifest.json")
    summary = read(path / "summary.json")
    if (summary["status"] != "complete" or identity(summary["cell"]) != key
            or identity(manifest["cell"]) != key or summary.get("pilot") or manifest.get("pilot")):
        raise ValueError(f"{path}: expected a complete full history with identity {key}")
    with (path / "runs.csv").open(newline="") as f:
        rows, skipped = [], Counter()
        for row in csv.DictReader(f):
            if row["status"] != "ok":
                skipped[row["status"]] += 1
                continue
            epoch = int(row["ceil_epoch"])
            checkpoint = row["checkpoint"]
            if checkpoint != f"{row['config_id']}-e{epoch}.pt" or Path(checkpoint).name != checkpoint:
                raise ValueError(f"{path}: invalid checkpoint identity {checkpoint!r}")
            rows.append(dict(checkpoint=checkpoint, ceil_epoch=epoch, config_id=row["config_id"],
                             requested_budget=float(row["requested_budget"])))
    if not rows or len(rows) != summary["rungs"]:
        raise ValueError(f"{path}: successful rung count differs from summary")
    if legacy is not None:
        if not legacy.is_file():
            raise FileNotFoundError(legacy)
    else:
        expected = {Path(row["checkpoint"]).with_suffix(".npz").name for row in rows}
        absent = expected - {f.name for f in (path / "logits").glob("*.npz")}
        if absent:
            raise ValueError(f"{path}: missing validation archive {min(absent)} ({len(absent)} missing)")
    return rows, dict(skipped), manifest["splits"]["validation"]["count"], None if legacy else summary["picks"]


def validation_arrays(path, legacy, rows):
    if legacy is not None:
        with np.load(legacy, allow_pickle=False) as pack:
            if pack["checkpoints"].tolist() != [row["checkpoint"] for row in rows]:
                raise ValueError(f"{legacy}: checkpoint order differs from successful runs.csv rows")
            y, z = pack["val_labels"], pack["val_logits"]
            if z.ndim != 3 or len(z) != len(rows):
                raise ValueError(f"{legacy}: invalid validation rung axis")
            yield from ((state, y) for state in z)
    else:
        for row in rows:
            artifact = path / "logits" / Path(row["checkpoint"]).with_suffix(".npz")
            with np.load(artifact, allow_pickle=False) as pack:
                yield pack["val_logits"], pack["val_labels"]


def oof_scores(z, y, folds):

    # Same calibrated arithmetic as vision_hpo_runner.validation_scores, retaining row-level NLL.
    x = z.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    target = x[np.arange(len(y)), y]
    nll, brier = np.empty(len(y)), np.empty(len(y))
    betas = []
    for fold in (0, 1):
        held = folds == fold
        beta = fit_beta_nll(x[~held], target[~held])
        betas.append(beta)
        e = np.exp(beta * x[held])
        den = e.sum(axis=1)
        p = e / den[:, None]
        nll[held] = np.log(den) - beta * target[held]
        brier[held] = 1. + np.einsum("ij,ij->i", p, p) - 2. * p[np.arange(held.sum()), y[held]]
    return dict(cal_NLL=float(nll.mean()), cal_Brier=float(brier.mean()), held_fold_betas=betas), nll


def compare_picks(a, b, wrong_a, wrong_b):
    n = len(a)
    order = np.argsort(-np.maximum(a, b), kind="stable")
    full_gap = float(b.mean() - a.mean())
    wrong_delta = int(wrong_a.sum()) - int(wrong_b.sum())
    trims = {}
    for pct in TRIMS:
        k = max(1, round(n * pct / 100))
        removed = order[:k]
        keep = np.ones(n, dtype=bool)
        keep[removed] = False
        gap = float(b[keep].mean() - a[keep].mean())
        wrong_a_tail, wrong_b_tail = wrong_a[removed], wrong_b[removed]
        mass_a, mass_b = float(a[removed][wrong_a_tail].sum()), float(b[removed][wrong_b_tail].sum())
        trims[str(pct)] = dict(
            n_removed=k, n_remaining=int(keep.sum()), removed_validation_rows=removed.tolist(),
            removed_gap_brier_minus_nll_nats=float((b[removed] - a[removed]).sum()),
            remaining_gap_brier_minus_nll_nats_per_example=gap,
            remaining_preference="cal_NLL" if gap > 0 else ("cal_Brier" if gap < 0 else "tie"),
            strict_reversal=full_gap > 0 and gap < 0,
            nll_pick_removed_wrong=int(wrong_a_tail.sum()), brier_pick_removed_wrong=int(wrong_b_tail.sum()),
            nll_pick_removed_wrong_nll_nats=mass_a, brier_pick_removed_wrong_nll_nats=mass_b,
            removed_wrong_burden_brier_minus_nll_nats=mass_b - mass_a,
        )
    return dict(val_wrong_nll_minus_brier=wrong_delta, val_error_nll_minus_brier_pp=100 * wrong_delta / n,
                full_gap_brier_minus_nll_nats_per_example=full_gap, trims=trims)


def score_history(path, legacy, rows, n_val, n_classes, saved_picks):

    best = {}
    labels = folds = None
    for row, (z, y) in zip(rows, validation_arrays(path, legacy, rows), strict=True):
        where = f"{path}/{row['checkpoint']}"
        if (z.shape != (n_val, n_classes) or z.dtype != np.float32 or not np.isfinite(z).all()
                or y.shape != (n_val,) or y.dtype != np.int64 or n_val < 2
                or y.min() < 0 or y.max() >= n_classes):
            raise ValueError(f"{where}: invalid validation logits or labels")
        if labels is None:
            labels, folds = y, split_folds(y)
        elif not np.array_equal(y, labels):
            raise ValueError(f"{where}: validation labels/order differ within history")
        scores, nll = oof_scores(z, y, folds)
        for rule in RULES:
            # Match the original search-rollup ordering.
            rank = scores[rule], -row["ceil_epoch"], row["config_id"]
            if rule not in best or rank < best[rule][0]:
                best[rule] = rank, row | scores, nll, z.argmax(axis=1) != y
    picks = {}
    for rule, (_, row, nll, wrong) in best.items():
        if saved_picks is not None and row["checkpoint"] != saved_picks[rule]:
            raise ValueError(f"{path}: {rule} pick differs from the recorded selection")
        losses = nll[wrong]
        picks[rule] = row | dict(val_wrong=int(wrong.sum()), val_error_pp=float(100 * wrong.mean()),
                                 val_wrong_nll_nats=float(losses.sum()),
                                 val_max_wrong_nll_nats=float(losses.max()) if len(losses) else None)
    same = picks["cal_NLL"]["checkpoint"] == picks["cal_Brier"]["checkpoint"]
    _, _, a, wa = best["cal_NLL"]
    _, _, b, wb = best["cal_Brier"]
    return dict(validation_n=n_val, picks=picks, same_pick=same,
                mechanism=None if same else compare_picks(a, b, wa, wb))


def summarize(histories):
    diffs = [h["mechanism"] for h in histories if not h["same_pick"]]
    strict = sum(d["full_gap_brier_minus_nll_nats_per_example"] > 0 for d in diffs)
    err = [d["val_wrong_nll_minus_brier"] for d in diffs]
    tails = {}
    for pct in TRIMS:
        trims = [d["trims"][str(pct)] for d in diffs]
        burden = [t["removed_wrong_burden_brier_minus_nll_nats"] for t in trims]
        tails[str(pct)] = dict(n_different=len(diffs), n_strict_full_nll_leads=strict,
                               strict_reversals=sum(t["strict_reversal"] for t in trims),
                               strict_leads_trimmed_to_tie=sum(
                                   d["full_gap_brier_minus_nll_nats_per_example"] > 0
                                   and t["remaining_preference"] == "tie"
                                   for d, t in zip(diffs, trims, strict=True)),
                               nll_pick_lighter_wrong_burden=sum(x > 0 for x in burden),
                               nll_pick_heavier_wrong_burden=sum(x < 0 for x in burden),
                               equal_wrong_burden=sum(x == 0 for x in burden),
                               nll_pick_more_errors_and_lighter_wrong_burden=sum(
                                   e > 0 and b > 0 for e, b in zip(err, burden, strict=True)),
                               mean_wrong_burden_brier_minus_nll_nats=fmean(burden) if burden else None)
    return dict(n_histories=len(histories), same_pick=len(histories) - len(diffs), different_pick=len(diffs),
                strict_full_nll_leads=strict, full_nll_ties=len(diffs) - strict,
                nll_pick_more_errors=sum(x > 0 for x in err), nll_pick_fewer_errors=sum(x < 0 for x in err),
                equal_errors=sum(x == 0 for x in err),
                mean_val_error_nll_minus_brier_pp=fmean(d["val_error_nll_minus_brier_pp"] for d in diffs)
                if diffs else None, trims=tails)


def analyze(reference, current, old, legacy_logits):
    inputs = [(identity(row["cell"]),
               (old if row["legacy"] else current) / row["source"],
               legacy_logits / (row["source"]+".npz") if row["legacy"] else None)
              for row in read(reference)["histories"]]
    if len({key for key, _, _ in inputs}) != 270 or sum(path is not None for _, _, path in inputs) != 126:
        raise ValueError("Expected 270 histories, including the original 126.")
    pending, coverage = [], {}
    for key, path, legacy in sorted(inputs):
        rows, skipped, n_val, saved = inspect_history(key, path, legacy)
        source = "replayed_logits" if legacy is not None else "saved_rung_logits"
        counts = coverage.setdefault(source, dict(histories=0, successful_rungs=0, skipped_rows=Counter()))
        counts["histories"] += 1
        counts["successful_rungs"] += len(rows)
        counts["skipped_rows"].update(skipped)
        if key[-1] in MONITORS:
            pending.append((key, path, legacy, rows, dict(source=source, successful_rungs=len(rows),
                                                        skipped_rows=skipped), n_val, saved))
    histories = []
    for key, path, legacy, rows, meta, n_val, saved in pending:
        cell = dict(zip(("dataset", "backbone", "seed", "proposer", "monitor"), key, strict=True))
        result = score_history(path, legacy, rows, n_val, CLASSES[cell["dataset"]], saved)
        histories.append(dict(cell=cell, directory=path.name, **meta, **result))
    groups = {"all": summarize(histories)}
    groups.update({m: summarize([h for h in histories if h["cell"]["monitor"] == m]) for m in MONITORS})
    return dict(method=METHOD, archive_coverage=coverage, summary=groups, histories=histories)


def markdown(result):
    def number(x):
        return "-" if x is None else f"{x:+.4f}"

    coverage = result["archive_coverage"]
    lines = ["# Vision 270: Proposition 1 mechanism", "",
             "Final archive: " + "; ".join(f"{k}: {v['histories']} histories, {v['successful_rungs']} successful rungs"
                                           for k, v in sorted(coverage.items())) + ".",
             f"[Per-history results and skipped-row counts]({STEM}.json).", ""]
    lines += [f"- {s}" for s in result["method"]]
    lines += ["", "| Online monitor | Different / all | Full NLL lead / tie (different picks) | "
              "NLL pick more / equal / fewer wrong | Mean error NLL minus Brier (pp) |",
              "|---|---:|---:|---:|---:|"]
    for name, s in result["summary"].items():
        lines.append(f"| {name} | {s['different_pick']} / {s['n_histories']} | "
                     f"{s['strict_full_nll_leads']} / {s['full_nll_ties']} | "
                     f"{s['nll_pick_more_errors']} / {s['equal_errors']} / {s['nll_pick_fewer_errors']} | "
                     f"{number(s['mean_val_error_nll_minus_brier_pp'])} |")
    lines += ["", "| Online monitor | Matched trim | Strict reversals / full NLL leads / different picks | "
              "Full leads trimmed to tie | NLL pick lighter / equal / heavier wrong burden (different picks) | "
              "NLL pick more wrong and lighter burden | Mean wrong burden Brier minus NLL (nats) |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, s in result["summary"].items():
        for pct, t in s["trims"].items():
            flips = f"{t['strict_reversals']} / {t['n_strict_full_nll_leads']} / {t['n_different']}"
            lines.append(f"| {name} | {pct}% | {flips} | {t['strict_leads_trimmed_to_tie']} | "
                         f"{t['nll_pick_lighter_wrong_burden']} / {t['equal_wrong_burden']} / "
                         f"{t['nll_pick_heavier_wrong_burden']} | "
                         f"{t['nll_pick_more_errors_and_lighter_wrong_burden']} | "
                         f"{number(t['mean_wrong_burden_brier_minus_nll_nats'])} |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--current", type=Path, required=True)
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--legacy-logits", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = analyze(args.reference, args.current, args.old, args.legacy_logits)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for suffix, content in (("json", json.dumps(result, indent=2, allow_nan=False) + "\n"),
                            ("md", markdown(result))):
        target = out / f"{STEM}.{suffix}"
        part = target.with_suffix(target.suffix + ".part")
        part.write_text(content)
        part.replace(target)
        print(target)


if __name__ == "__main__":
    main()
