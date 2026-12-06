"""Reproduce the published crossed cells, then add same-temperature Brier returns."""

from collections import defaultdict
import csv
import gzip
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path
from random import Random
from statistics import fmean
import argparse


from replay_support import HISTORY, RETURNS, SUPPORT, TIE, actions, summarize_groups, support, support_size


TS_BRIER = "xfit_TS_Brier_same_beta"
TS_NLL = "xfit_TS_NLL"
RULES = (*RETURNS, TS_BRIER)
COLUMNS = dict(raw_NLL="raw_nll", brier="raw_brier", error_pp="val_err_pp",
               xfit_TS_NLL="ts_nll_oof", xfit_TS_Brier_same_beta="ts_brier_oof_same_beta")
BETAS = ("beta_fold0", "beta_fold1", "beta_star_narrow")
FLAGS = ("beta_fold0_at_20", "beta_fold1_at_20", "beta_star_narrow_at_20", "any_narrow_beta_at_20")
VSCHED = ((2, 6, 20), (5, 10, 20))
VSCOPE = ("all_reported", "survivor_cap")
VSTEPS, LSTEPS = tuple(range(1, 21)), tuple(range(32, 513, 32))
VFIELD = ("schedule", "scope", "history", "return_rule")
LFIELD = ("library", "pool", "model_id", "pruning", "scope", "history", "return_rule")
PANELS = ("task", "seed")
BOOT_SEED, BOOT_DRAWS = 20261204, 20_000


def read_gzip(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def load_states(path, domain, steps, tasks, width):
    val, test = defaultdict(lambda: defaultdict(dict)), {}
    with gzip.open(path, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            panel = (row["task"], int(row["seed"]))
            c, t = row["state_id"], int(row["epoch" if domain == "vision" else "step"])
            assert (c, t) not in test
            metrics = {rule: float(row[col]) for rule, col in COLUMNS.items()}
            betas = {k: float(row[k]) for k in BETAS}
            flags = {k: int(row[k]) for k in FLAGS}
            assert all(isfinite(x) for x in metrics.values())
            expected = [int(beta >= 20) for beta in betas.values()]
            assert list(flags.values()) == [*expected, max(expected)]
            val[panel][c][t] = dict(metrics, **betas, **flags)
            test[c, t] = float(row["test_err_pp"])
    assert len(val) == tasks * 3 and len({task for task, _ in val}) == tasks
    assert all({s for name, s in val if name == task} == {0, 1, 2} for task, _ in val)
    assert all(len(panel) == width and all(tuple(sorted(v)) == steps for v in panel.values())
               for panel in val.values())
    assert all(0 <= value <= 100 for value in test.values())
    return val, test


def vision_support(val, schedule, history):
    active, ends, reported = sorted(val), {}, set()
    for epoch, keep in zip(schedule, (8, 3, 3), strict=True):
        for c in active:
            ends[c] = epoch
            reported.add((c, epoch))
        active = sorted(active, key=lambda c: (val[c][epoch][history], c))[:keep]
    scopes = support(ends, reported, VSTEPS, 20)
    work = sum(ends.values())
    assert tuple(map(len, scopes.values())) == (35, work, 9, 3)
    return work, scopes


def vision_contexts(states, schedules, histories, old_states=None):
    for (task, seed), val in sorted(states.items()):
        for schedule, history in product(schedules, histories):
            work, scopes = vision_support(val, schedule, history)
            if old_states is not None:
                assert (work, scopes) == vision_support(old_states[task, seed], schedule, history)
            yield dict(task=task, seed=seed, schedule="/".join(map(str, schedule)),
                       history=history, work=work), val, scopes


def llm_contexts(states, frozen):
    for h in frozen["histories"]:
        val = states[h["task"], h["seed"]]
        ends = h["ends"]
        reports = {tuple(item) for item in h["reports"]}
        assert set(ends) == set(val) and sum(ends.values()) == h["work"]
        assert len(reports) == len(h["reports"]) and set(ends.items()) <= reports
        scopes = support(ends, reports, LSTEPS, LSTEPS[-1])
        yield {k: v for k, v in h.items() if k not in ("ends", "reports")}, val, scopes


def select(val, eligible, rule):
    if rule != TS_BRIER:
        return actions(val, eligible, rule)
    c, t = min(eligible, key=lambda item: (val[item[0]][item[1]][rule], *item))
    score = val[c][t][rule]
    return dict(candidate=c, step=t, val_score=score, val_metrics=val[c][t],
                tie_count=sum(val[k][s][rule] == score for k, s in eligible),
                tie_rule=TIE[TS_NLL])


def evaluate(contexts, test, use_scopes, rules):
    result = []
    for meta, val, scopes in contexts:
        for scope in use_scopes:
            eligible = scopes[scope]
            size = support_size(eligible)
            for rule in rules:
                action = select(val, eligible, rule)
                err = test[action["candidate"], action["step"]]
                result.append(dict(meta, scope=scope, return_rule=rule, action=action,
                                   test_error_pp=err, **size))
    return result


def keyed(rows, fields):
    index = {tuple(r[k] for k in fields): r for r in rows}
    assert len(index) == len(rows), fields
    return index


def verify(rows, archived, paper, fields):
    estimate, reference = (keyed(x, (*PANELS, *fields)) for x in (rows, archived))
    assert estimate.keys() == reference.keys()
    for key, r in estimate.items():
        a = reference[key]
        for col in ("work", "eligible_states", "eligible_candidates", "earliest_step", "latest_step",
                    "history_id"):
            assert r.get(col) == a.get(col), (key, col, r.get(col), a.get(col))
        for col in ("candidate", "step", "tie_count", "tie_rule"):
            assert r["action"][col] == a["action"][col], (key, col, r["action"][col], a["action"][col])
        assert isclose(r["test_error_pp"], a["test_error_pp"], abs_tol=1e-12, rel_tol=0), key
    got, want = (keyed(x, fields) for x in (summarize_groups(rows, fields), paper))
    assert got.keys() == want.keys()
    for key, r in got.items():
        for col in ("planned", "complete", "mean_test_error_pp", "mean_work", "mean_states"):
            assert isclose(r[col], want[key][col], abs_tol=1e-12, rel_tol=0), (key, col, r[col], want[key][col])
    return dict(paper_cells=len(got), panel_returns=len(estimate))


def interval(values, draws):
    sims = sorted(fmean(values[i] for i in draw) for draw in draws)

    def percentile(p):
        pos = p * (len(sims) - 1)
        i = int(pos)
        return sims[i] + (pos - i) * (sims[i + 1] - sims[i])

    return [percentile(.025), percentile(.975)]


def task_means(by_context):
    by_panel = defaultdict(list)
    for (task, seed, *_), value in by_context.items():
        by_panel[task, seed].append(value)
    by_task = defaultdict(list)
    for (task, _), values in sorted(by_panel.items()):
        by_task[task].append(fmean(values))
    return {task: fmean(values) for task, values in sorted(by_task.items())}


def raw_history_inference(rows, scopes, context_fields):
    raw = [r for r in rows if r["history"] == "raw_NLL"]
    tasks = sorted({r["task"] for r in raw})
    rng = Random(BOOT_SEED)
    draws = [[rng.randrange(len(tasks)) for _ in tasks] for _ in range(BOOT_DRAWS)]

    def summary(values):
        means = task_means(values)
        assert list(means) == tasks
        return dict(mean_pp=fmean(means.values()), ci95_pp=interval(list(means.values()), draws),
                    task_mean_pp=means, contexts=len(values), tasks=len(tasks))

    out = {}
    for scope in scopes:
        groups = {rule: keyed([r for r in raw if r["scope"] == scope and r["return_rule"] == rule],
                              (*PANELS, *context_fields)) for rule in RULES}
        ref = groups[TS_BRIER]
        assert all(group.keys() == ref.keys() for group in groups.values())
        cells, paired = {}, {}
        for rule, group in groups.items():
            cells[rule] = summary({key: r["test_error_pp"] for key, r in group.items()})
            cells[rule]["selected_flags"] = {
                col: sum(r["action"]["val_metrics"][col] for r in group.values()) for col in FLAGS
            }
            if rule != TS_BRIER:
                paired[rule] = summary({key: ref[key]["test_error_pp"] - r["test_error_pp"]
                                        for key, r in group.items()})
                paired[rule]["changed_checkpoints"] = sum(
                    (r["action"]["candidate"], r["action"]["step"]) !=
                    (ref[key]["action"]["candidate"], ref[key]["action"]["step"])
                    for key, r in group.items())
        out[scope] = dict(returns=cells, paired_ts_brier_minus=paired)
    return out


def run(args):
    paper = json.loads(args.reference.read_text())
    vision, vtest = load_states(args.vision_states, "vision", VSTEPS, 10, 24)
    llm, ltest = load_states(args.language_states, "llm", LSTEPS, 6, 16)
    va = read_gzip(args.vision_reference)["panels"]
    la = read_gzip(args.language_reference)
    frozen = read_gzip(args.language_support)
    for key in ("terminal_sha256", "stage1_validation_sha256"):
        assert la[key] == frozen[key], key
    old_vstates = {(r["task"], r["seed"]): {c: {int(t): m for t, m in values.items()}
                   for c, values in r["states"].items()} for r in va}
    v_old = evaluate(vision_contexts(vision, VSCHED, HISTORY, old_vstates), vtest, SUPPORT, RETURNS)
    l_old = evaluate(llm_contexts(llm, frozen), ltest, SUPPORT, RETURNS)
    checks = dict(
        vision=verify(v_old, [row for panel in va for row in panel["cross_replay"]],
                      paper["vision_replay_equal_seed"], VFIELD),
        llm=verify(l_old, [r for r in la["crossed_rows"] if r["pool"] == "cross_16"],
                   paper["llm_crossed_summary_16cand"], LFIELD),
    )
    print("Reproduced existing cells before extending:", checks, flush=True)

    vrows = [r for r in v_old if r["schedule"] == "5/10/20" and r["scope"] in VSCOPE]
    vrows += evaluate(vision_contexts(vision, VSCHED[1:], HISTORY), vtest, VSCOPE, (TS_BRIER,))
    vrows += evaluate(vision_contexts(vision, VSCHED[1:], (TS_NLL,)), vtest, VSCOPE, RULES)
    lrows = l_old + evaluate(llm_contexts(llm, frozen), ltest, SUPPORT, (TS_BRIER,))
    for rows, fields, expected in ((vrows, VFIELD, 1200), (lrows, LFIELD, 10800)):
        assert len(keyed(rows, (*PANELS, *fields))) == expected

    return dict(verification=checks,
                bootstrap=dict(draws=BOOT_DRAWS, seed=BOOT_SEED, cluster="task",
                               interval="95% percentile, shared draws for paired return differences",
                               weighting="equal contexts inside task/seed, then equal seeds, then equal tasks"),
                vision=dict(crossed=summarize_groups(vrows, VFIELD),
                            raw_history=raw_history_inference(vrows, VSCOPE, ("schedule",))),
                llm=dict(crossed=summarize_groups(lrows, LFIELD),
                         raw_history=raw_history_inference(lrows, SUPPORT, ("library", "pruning")))), vrows, lrows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("vision-states", "language-states", "reference", "vision-reference",
                "language-reference", "language-support", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary, vision_rows, llm_rows = run(args)
    (args.output / "crossed_replay.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    payload = json.dumps(dict(vision=vision_rows, llm=llm_rows), separators=(",", ":"), allow_nan=False)
    (args.output / "crossed_returns.json.gz").write_bytes(gzip.compress(payload.encode(), mtime=0))
    print("Wrote 1,200 vision and 10,800 LLM panel returns and their summary.")
