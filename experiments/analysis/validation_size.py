"""CPU-only whole-pool validation size replay with disjoint held-out scoring."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
from statistics import fmean

import numpy as np
from scipy.special import logsumexp
from archive_scores import fit_beta as language_beta, fit_beta_nll, split_folds
from pool_inputs import language_panels, load_candidate, vision_panels

language_folds = vision_folds = split_folds


SEED, DRAWS = 20261204, 10000
RULES = ("raw_NLL", "cal_NLL", "cal_Brier", "raw_Brier", "VE_latest", "VE_earliest",
         "VE_latest_then_TS", "final_step_VE")
REFERENCES = ("cal_NLL", "VE_latest", "VE_latest_then_TS")
METRICS = ("test_error_pct", "test_cal_nll_mnats")


@dataclass
class Cohort:
    design: str
    repeats: tuple
    val: np.ndarray
    fit_test: np.ndarray
    eval_test: np.ndarray
    labels: np.ndarray
    folds: np.ndarray


def stratified_take(labels, n, rng):
    """Proportional largest-remainder quotas; sample within each class without replacement."""
    groups = [np.flatnonzero(labels == k) for k in np.unique(labels)]
    if not 0 < n <= len(labels):
        raise ValueError(f"Cannot draw {n} of {len(labels)} examples")
    q, remainder = np.divmod(n * np.array([len(g) for g in groups]), len(labels))
    order = np.lexsort((rng.random(len(groups)), -remainder))
    q[order[:n-int(q.sum())]] += 1
    return np.sort(np.concatenate([rng.choice(g, int(k), replace=False) for g, k in zip(groups, q, strict=True)]))


def make_cohorts(panel):
    val, test = (panel.labels[r] for r in ("val", "test"))
    nval, ntest = len(val), len(test)
    all_val, all_test, empty = np.arange(nval), np.arange(ntest), np.empty(0, dtype=int)
    folds = vision_folds if panel.domain == "vision" else language_folds
    rng = np.random.default_rng(np.random.SeedSequence([SEED, panel.seed, *panel.task.encode("ascii")]))

    def make(design, reps, v, t, h):
        if (len(np.unique(v)) != len(v) or len(np.unique(t)) != len(t)
                or len(np.unique(h)) != len(h) or np.intersect1d(t, h).size
                or len(t) + len(h) != ntest):
            raise ValueError("Non-disjoint or incomplete resampling roles")
        labels = np.concatenate((val[v], test[t]))
        return Cohort(design, reps, v, t, h, labels, folds(labels))

    sizes = (100, 250, 500) if panel.domain == "vision" else (100, 200)
    out = [make(f"val_{n}", (r,), stratified_take(val, n, rng), empty, all_test)
           for n in sizes for r in range(20)]
    # The twenty full-val repetitions are the exact same cohort and fold fit.
    out.append(make("full_val", tuple(range(20)), all_val, empty, all_test))
    a = stratified_take(test, ntest // 2, rng)
    b = np.setdiff1d(all_test, a, assume_unique=True)
    out.extend(make("val_plus_half_test", (i,), all_val, fitting, held)
               for i, (fitting, held) in enumerate(((a, b), (b, a))))
    return out


def selection_view(logits, cohort):
    return np.concatenate((logits["val"][cohort.val], logits["test"][cohort.fit_test]), axis=0)


def fit(cal_x, labels, language):
    if language:
        valid = np.isfinite(cal_x)
        x = np.where(valid, cal_x, 0).astype(np.float32)
        return language_beta(x, valid, x[np.arange(len(x)), labels])
    return fit_beta_nll(cal_x, cal_x[np.arange(len(cal_x)), labels])


def centered(x, language):
    z = x.astype(np.float64)
    z -= z.max(axis=1, keepdims=True)
    # Match lm_runner.validation_scores' centered float32 option scores.
    return z.astype(np.float32) if language else z


def losses(x, labels, beta, *, language_oof=False):
    q = x.astype(np.float64) * beta
    log_z = logsumexp(q, axis=1)
    idx = np.arange(len(x)), labels
    log_p = q - log_z[:, None]
    p = np.exp(log_p)
    p[idx] -= 1
    brier = np.einsum("ij,ij->i", p, p)
    if language_oof:
        q32 = x * beta
        nll = logsumexp(q32, axis=1) - q32[idx]
    else:
        nll = log_z - q[idx]
    return nll, brier


def validation_scores(x, y, folds, language):
    raw_nll, raw_brier = losses(x, y, 1.)
    nll_sum = brier_sum = 0.
    for held in (0, 1):
        keep = folds == held
        beta = fit(x[~keep], y[~keep], language)
        nll, brier = losses(x[keep], y[keep], beta, language_oof=language)
        nll_sum += nll.sum(dtype=np.float64)
        brier_sum += brier.sum(dtype=np.float64)
    return (float(raw_nll.mean()), float(nll_sum / len(y)), float(brier_sum / len(y)),
            float(raw_brier.mean()), int(np.count_nonzero(x.argmax(axis=1) != y)))


def rank_keys(scores, step, cap, ordinal):
    nll, ts, cb, rb, ve = scores
    tail = (ordinal, step)
    return ((nll, *tail), (ts, *tail), (cb, *tail), (rb, *tail),
            (ve, -step, ordinal), (ve, step, ordinal), (ve, -step, ts, ordinal),
            (ve, ordinal) if step == cap else None)


def update_ties(a, b):
    """Tuple is min error count, number tied, latest tied step, number at that step."""
    if a is None or b[0] < a[0]:
        return b
    if b[0] > a[0]:
        return a
    latest = max(a[2], b[2])
    return a[0], a[1]+b[1], latest, (a[3] if a[2] == latest else 0) + (b[3] if b[2] == latest else 0)


def merge_winners(best, options):
    for i, winner in enumerate(options):
        if winner is not None and (best[i] is None or winner[0] < best[i][0]):
            best[i] = winner


def select_chunk(job):
    panel, cohorts, candidates = job
    best = [[None] * len(RULES) for _ in cohorts]
    ties = [None for _ in cohorts]
    language = panel.domain == "language"
    for ordinal in candidates:
        logits = load_candidate(panel, panel.candidates[ordinal])
        for i, step in enumerate(panel.steps):
            # Center once per archived row; held-out rows never reach validation_scores.
            z = {r: centered(x[i], language) for r, x in logits.items()}
            for j, cohort in enumerate(cohorts):
                v = validation_scores(selection_view(z, cohort), cohort.labels, cohort.folds, language)
                keys = rank_keys(v, step, panel.steps[-1], ordinal)
                merge_winners(best[j], [None if k is None else (k, ordinal, i, v) for k in keys])
                ties[j] = update_ties(ties[j], (v[-1], 1, step, 1))
    return panel.key, best, ties


def heldout_metrics(logits, cohort, test_labels, language):
    # Full fit only on the selected checkpoint and only on the assigned fit cohort.
    beta = fit(centered(selection_view(logits, cohort), language), cohort.labels, language)
    labels = test_labels[cohort.eval_test]
    x = logits["test"][cohort.eval_test]
    nll, _ = losses(centered(x, False), labels, beta)
    nerr = int(np.count_nonzero(x.argmax(axis=1) != labels))
    return dict(beta=float(beta), test_error_count=nerr, test_error_pct=100*nerr/len(labels),
                test_cal_nll_mnats=1000*float(nll.mean()))


def evaluate_panel(job):
    panel, cohorts, best, ties = job
    language = panel.domain == "language"
    by_candidate = defaultdict(list)
    outcomes = [dict() for _ in cohorts]
    for j, winners in enumerate(best):
        for rule, (_, c, s, scores) in zip(RULES, winners, strict=True):
            by_candidate[c].append((j, rule, s, scores))
    for c, picks in by_candidate.items():
        path = panel.candidates[c]
        logits = load_candidate(panel, path)
        ident = path.name.removesuffix(".logits.npz") if not language else path.parent.name
        metrics = {}
        for j, rule, s, scores in picks:
            if (j, s) not in metrics:
                metrics[j, s] = heldout_metrics({r: x[s] for r, x in logits.items()}, cohorts[j],
                                               panel.labels["test"], language)
            outcomes[j][rule] = dict(candidate=ident, step=panel.steps[s], val_error_count=scores[-1],
                                     selection_scores=dict(zip(RULES[:4], scores[:4], strict=True)),
                                     **metrics[j, s])
    rows = []
    for cohort, returned, tie in zip(cohorts, outcomes, ties, strict=True):
        rows.append(dict(domain=panel.domain, task=panel.task, seed=panel.seed, K=panel.classes,
                         n_val=len(cohort.labels), n_test=len(cohort.eval_test), design=cohort.design,
                         repeats=cohort.repeats,
                         val_indices=cohort.val.tolist() if cohort.design not in
                         ("full_val", "val_plus_half_test") else None,
                         repurposed_test_indices=cohort.fit_test.tolist(),
                         minimum_ve_ties=tie[1], latest_minimum_ve_ties=tie[3], returned=returned))
    print(f"{panel.domain}/{panel.task}/s{panel.seed}: {len(rows)} matched selections", flush=True)
    return rows


def grouped(rows, key):
    result = defaultdict(list)
    for row in rows:
        result[key(row)].append(row)
    return sorted(result.items())


def task_means(rows, metric, rule, reference=None):
    def per_row(r):
        a = r["returned"][rule][metric]
        return a if reference is None else a-r["returned"][reference][metric]

    return [fmean(fmean(per_row(r) for r in panel) for _, panel in grouped(task, lambda r: r["seed"]))
            for _, task in grouped(rows, lambda r: r["task"])]


def summarize(rows):
    tasks = sorted({r["task"] for r in rows})
    ids = np.random.default_rng(SEED).integers(len(tasks), size=(DRAWS, len(tasks)))
    contrasts = {}
    for rule in REFERENCES:
        contrasts[rule] = {}
        for m in METRICS:
            means = np.asarray(task_means(rows, m, "cal_Brier", rule))
            contrasts[rule][m] = dict(mean=float(means.mean()), ci95=None if len(tasks) == 1 else
                                       np.quantile(means[ids].mean(axis=1), [.025, .975]).tolist())
    return dict(tasks=tasks, n_panels=len({(r["task"], r["seed"]) for r in rows}), n_cohorts=len(rows),
                n_repetitions=sum(len(r["repeats"]) for r in rows),
                n_val=sorted({r["n_val"] for r in rows}), n_test=sorted({r["n_test"] for r in rows}),
                K=sorted({r["K"] for r in rows}),
                tied_minima=sum(r["minimum_ve_ties"] > 1 for r in rows),
                tied_latest_minima=sum(r["latest_minimum_ve_ties"] > 1 for r in rows),
                means={rule: {m: fmean(task_means(rows, m, rule)) for m in METRICS} for rule in RULES},
                contrasts=contrasts)


def summaries(rows):
    domain_design = lambda r: (r["domain"], r["design"])
    return {
        "by_modality_design": [dict(domain=k[0], design=k[1], **summarize(g))
                               for k, g in grouped(rows, domain_design)],
        "by_task": [dict(domain=k[0], design=k[1], task=k[2], **summarize(g))
                    for k, g in grouped(rows, lambda r: (*domain_design(r), r["task"]))],
        "by_n_val": [dict(domain=k[0], design=k[1], **summarize(g))
                     for k, g in grouped(rows, lambda r: (*domain_design(r), r["n_val"]))],
        "by_n_val_per_class": [dict(domain=k[0], design=k[1], ratio=str(k[2]), n_val_per_K=float(k[2]), **summarize(g))
                               for k, g in grouped(rows, lambda r: (*domain_design(r), Fraction(r["n_val"], r["K"])))],
    }


def joined(ns):
    return "/".join(map(str, ns))


def md_report(result):
    lines = ["# Whole-pool validation-size replay", "",
             "All 30 vision panels (480 trained states each) and 18 MC language panels (256 trained states each).",
             "All rules share the same sampled examples and folds. Both calibrated selectors use the same",
             "two NLL-fit inverse temperatures, scoring only their opposite folds. Held-out NLL uses a",
             "new temperature fitted on all assigned validation examples after the state is chosen.",
             "Smaller subsets are stratified and drawn without replacement. Full-val repeats reuse one identical fit.",
             "The expanded arm swaps the two stratified halves of original test; with odd test size",
             "the complementary halves differ by one. Full-test and swapped-half rows use different evaluation support.",
             "K is the frozen vision class count or the language task's maximum validation option count.",
             "Cells are test error (%) / held-out calibrated NLL (mnats); lower is better.",
             "Means weight tasks equally, seeds equally within task, and distinct cohorts equally within seed.",
             "Paired 95% bootstrap intervals resample tasks (10,000 draws); one-task strata have no task interval.",
             "The exact n/K table includes SUN397; a single-task cell is descriptive.", ""]
    for name, group in result["summary"].items():
        lines += [f"## {name.replace('_', ' ')}", "",
                  "| Scope | n val | n test | K | Panels | Cohorts | Reps | " + " | ".join(RULES) + " |",
                  "|" + "---|" * (7 + len(RULES))]
        for r in group:
            scope = " / ".join(str(r[k]) for k in ("domain", "design", "task", "ratio") if k in r)
            metrics = [f"{r['means'][rule][METRICS[0]]:.3f} / {r['means'][rule][METRICS[1]]:.2f}" for rule in RULES]
            prefix = [scope, joined(r["n_val"]), joined(r["n_test"]), joined(r["K"]),
                      str(r["n_panels"]), str(r["n_cohorts"]), str(r["n_repetitions"])]
            lines.append("| " + " | ".join(prefix + metrics) + " |")
        lines.append("")
    lines += ["## Paired contrasts by modality and design", "",
              "Each difference is cal_Brier minus the named rule. JSON includes task, exact-size and exact-ratio contrasts.", "",
              "| Modality | Design | Ref | Error pp [95%] | NLL mnats [95%] | VE ties / latest ties |",
              "|---|---|---|---:|---:|---:|"]

    def contrast(d):
        ci = d["ci95"]
        return f"{d['mean']:+.3f}" + (f" [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci is not None else "")

    for r in result["summary"]["by_modality_design"]:
        for ref, v in r["contrasts"].items():
            lines.append(f"| {r['domain']} | {r['design']} | {ref} | {contrast(v[METRICS[0]])} | "
                         f"{contrast(v[METRICS[1]])} | {r['tied_minima']} / {r['tied_latest_minima']} |")
    return "\n".join(lines) + "\n"


def run(vision, language, splits, workers):
    lm = language_panels(language, splits)
    panels = vision_panels(vision) + lm
    cohorts = {p.key: make_cohorts(p) for p in panels}
    merged = {p.key: ([[None] * len(RULES) for _ in cohorts[p.key]], [None] * len(cohorts[p.key])) for p in panels}
    jobs = [(p, cohorts[p.key], range(start, min(start+4, len(p.candidates))))
            for p in sorted(panels, key=lambda p: -p.classes)
            for start in range(0, len(p.candidates), 4)]
    print(f"Validation-size inputs: 30 x 480 vision, 18 x 256 language; {len(jobs)} chunks", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (key, best, ties) in enumerate(pool.map(select_chunk, jobs), start=1):
            target, counts = merged[key]
            for j in range(len(best)):
                merge_winners(target[j], best[j])
                counts[j] = update_ties(counts[j], ties[j])
            if i % 24 == 0 or i == len(jobs):
                print(f"Validation selection chunks: {i}/{len(jobs)}", flush=True)
        plans = [(p, cohorts[p.key], *merged[p.key]) for p in panels]
        rows = [row for group in pool.map(evaluate_panel, plans) for row in group]
    expected = {"vision": (30 * 63, 30 * 82), "language": (18 * 43, 18 * 62)}
    for domain, group in grouped(rows, lambda r: r["domain"]):
        actual = len(group), sum(len(r["repeats"]) for r in group)
        if actual != expected[domain] or any(r["returned"].keys() != set(RULES) for r in group):
            raise ValueError(f"Incomplete validation-size denominator for {domain}: {actual}")
    return dict(seed=SEED, bootstrap_draws=DRAWS,
                denominators=expected,
                index_convention="Zero-based within the original role. Null val_indices means all original val; "
                                 "heldout is original test minus repurposed_test_indices.",
                summary=summaries(rows), cohorts=rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("vision", "language", "splits", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--workers", required=True, type=int)
    args = cli.parse_args()
    result = run(args.vision, args.language, args.splits, args.workers)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "validation_size.json").open("x") as f:
        json.dump(result, f, allow_nan=False)
    with (args.out / "validation_size.md").open("x") as f:
        f.write(md_report(result))


if __name__ == "__main__":
    main()
