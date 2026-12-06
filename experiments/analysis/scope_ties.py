"""Recompute validation-error returns with one tie convention across scopes."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from pool_inputs import language_panels, load_candidate, vision_panels
from validation_size import centered

def read(path):
    return json.loads(Path(path).read_text())


def panel_result(work):
    panel, reference, anchor = work
    language = panel.domain == "language"
    targets = {}
    one_run, one_family = defaultdict(list), defaultdict(list)

    def family(ident):
        return ident.split("__")[0 if language else 1]

    for ordinal, path in enumerate(panel.candidates):
        ident = path.parent.name if language else path.name.removesuffix(".logits.npz")
        logits = load_candidate(panel, path)
        for i, step in enumerate(panel.steps):
            val = int(np.count_nonzero(centered(logits["val"][i], language).argmax(axis=1) != panel.labels["val"]))
            test = int(np.count_nonzero(logits["test"][i].argmax(axis=1) != panel.labels["test"]))
            row = dict(candidate=ident, step=step, ordinal=ordinal, val_errors=val, test_errors=test,
                       test_error_pct=100*test/len(panel.labels["test"]))
            targets[ident, step] = row
            one_run[ident].append(row)
            one_family[family(ident)].append(row)

    def key(row):
        return row["val_errors"], -row["step"], row["ordinal"]

    full = min(targets.values(), key=key)
    if (full["candidate"], full["step"], full["val_errors"], full["test_errors"]) != (
            anchor["candidate"], anchor["step"], anchor["val_error_count"], anchor["test_error_count"]):
        raise ValueError(f"Full-pool validation-error anchor differs: {panel.key}")
    scopes = {}
    for name, grouping, old_scope in (
            ("one_run", one_run, "within_trajectory" if language else "within_traj"),
            ("one_family", one_family, "within_backbone_4")):
        old = reference[old_scope]["error_latest"]
        group_key = family if name == "one_family" else lambda ident: ident
        old_picks = {group_key(ident): targets[ident, step] for ident, step in old["picks"]}
        if len(old_picks) != len(old["picks"]) or old_picks.keys() != grouping.keys():
            raise ValueError(f"Reference and current pool membership differs: {panel.key}/{name}")
        pools = []
        for group, candidates in sorted(grouping.items()):
            expected = 4 if name == "one_family" else 1
            if len(candidates) != expected * len(panel.steps):
                raise ValueError(f"Unexpected scope size: {panel.key}/{group}")
            new = min(candidates, key=key)
            pools.append(dict(pool=group, latest_error=new, reference=old_picks[group], changed=new != old_picks[group]))
        old_mean = fmean(p["reference"]["test_error_pct"] for p in pools)
        if abs(old_mean - old["means"]["err"]) > 1e-9:
            raise ValueError(f"Reference held-out error does not reproduce: {panel.key}/{name}")
        scopes[name] = dict(latest_error_mean_pct=fmean(p["latest_error"]["test_error_pct"] for p in pools),
                            reference_mean_pct=old_mean, pools=pools)
    return dict(domain=panel.domain, task=panel.task, seed=panel.seed, scopes=scopes)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("latest_error", type=Path)
    cli.add_argument("reference", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--workers", type=int, default=16)
    for kind in ("vision", "language", "splits"):
        cli.add_argument("--" + kind, type=Path, required=True)
    a = cli.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    latest_error, reference = read(a.latest_error), read(a.reference)
    panels = vision_panels(a.vision) + language_panels(a.language, a.splits)
    anchors = {(r["domain"], r["task"], r["seed"]): r["returned"]["VE_latest"]
               for r in latest_error["cohorts"] if r["design"] == "full_val"}
    old = {("language" if d == "llm" else d, p["task"], p["seed"]): p["comparison"]
           for d in ("vision", "llm") for p in reference[d]["panels"]}
    if len(panels) != 48 or {p.key for p in panels} != set(anchors) or anchors.keys() != old.keys():
        raise ValueError("Full-pool panels differ between the reference and validation-size analyses")
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        panels = list(pool.map(panel_result, ((p, old[p.key], anchors[p.key]) for p in panels)))
    summary = []
    for domain in ("language", "vision"):
        d = [p for p in panels if p["domain"] == domain]
        for scope in ("one_run", "one_family"):
            s = [p["scopes"][scope] for p in d]
            summary.append(dict(domain=domain, scope=scope, panels=len(s),
                                latest_error_mean_pct=fmean(x["latest_error_mean_pct"] for x in s),
                                reference_mean_pct=fmean(x["reference_mean_pct"] for x in s),
                                pools=sum(len(x["pools"]) for x in s),
                                changed_pools=sum(p["changed"] for x in s for p in x["pools"]),
                                changed_panels=sum(any(p["changed"] for p in x["pools"]) for x in s)))
    result = dict(summary=summary, panels=panels, full_pool_anchors_matched=len(panels),
                  validation_size_source=str(a.latest_error), reference_source=str(a.reference))
    (a.out / "scope_validation_error.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = ["# Table S5 VE Scope Check", "", "For each pool: fewest validation errors, latest step, "
             "then the original candidate order. Averages give each panel equal weight, after "
             "averaging its pools. All 48 full-pool winners and their validation/test error counts match the validation-size analysis.",
             "", "| Domain | Scope | Latest-tie test error % | Reference test error % | Changed pools / total | Panels changed |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for r in summary:
        scope = ("one run" if r["scope"] == "one_run" else
                 ("one model" if r["domain"] == "language" else "one backbone"))
        lines.append(f"| {r['domain']} | {scope} | {r['latest_error_mean_pct']:.6f} | {r['reference_mean_pct']:.6f} | "
                     f"{r['changed_pools']} / {r['pools']} | {r['changed_panels']} / {r['panels']} |")
    lines += ["", "Changed pools count a different returned candidate or step, even if the test error ties. "
              "See [the per-panel results](scope_validation_error.json).", ""]
    (a.out / "scope_validation_error.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
