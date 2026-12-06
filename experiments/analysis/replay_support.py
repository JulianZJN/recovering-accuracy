"""Validation-only common returns over explicit trained and reported states."""

from collections import defaultdict
from statistics import fmean


HISTORY = ("raw_NLL", "brier", "error_pp")
RETURNS = (*HISTORY, "xfit_TS_NLL")
SUPPORT = ("all_reported", "all_reached", "survivor_reported", "survivor_cap")
TIE = {
    k: "minimum validation; latest step then stable candidate ID" if k == "error_pp"
    else "minimum validation; stable candidate ID then earliest step"
    for k in RETURNS
}


def support(ends, reported, trained_steps, cap):
    reached = {(c, t) for c, end in ends.items() for t in trained_steps if t <= end}
    survivors = {c for c, e in ends.items() if e == cap}
    if not reported <= reached:
        raise ValueError("A report lies outside the trained prefix")
    return dict(all_reported=reported, all_reached=reached,
                survivor_reported={(c, t) for c, t in reported if c in survivors},
                survivor_cap={(c, cap) for c in survivors})


def actions(validation, eligible, rule):
    def key(state):
        candidate, step = state
        base = validation[candidate][step][rule]
        return ((base, -step, candidate) if rule == "error_pp" else (base, candidate, step))

    if not eligible:
        return None
    c, t = min(eligible, key=key)
    values = [validation[k][s][rule] for k, s in eligible]
    score = validation[c][t][rule]
    return dict(candidate=c, step=t, val_score=score, val_metrics=validation[c][t],
                tie_count=values.count(score), tie_rule=TIE[rule])


def summarize_groups(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in fields)].append(row)
    return [dict(zip(fields, key, strict=True), planned=len(group),
                 complete=sum(r["test_error_pp"] is not None for r in group),
                 mean_test_error_pp=mean_or_none(r["test_error_pp"] for r in group),
                 mean_work=fmean(r["work"] for r in group),
                 mean_states=fmean(r["eligible_states"] for r in group))
            for key, group in sorted(groups.items())]


def mean_or_none(xs):
    y = [v for v in xs if v is not None]
    return fmean(y) if y else None


def support_size(eligible):
    return dict(eligible_states=len(eligible), eligible_candidates=len({c for c, _ in eligible}),
                earliest_step=min((t for _, t in eligible), default=None),
                latest_step=max((t for _, t in eligible), default=None))
