"""Replay validation ties and SMAC incumbents on fixed language search histories."""

import argparse
from collections import defaultdict
from importlib.metadata import version
import json
import logging
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

import gzip
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from search_stats import paired_stats

EXPECTED_TEST = {"arc_challenge": 800, "openbookqa": 496, "medqa": 800}


def jsonl(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


MODES = ("highest_observed_budget", "highest_budget", "any_budget")
RULES = ("ve_latest", "ve_earliest", "ve_raw_brier", "ve_cal_brier", "all_cal_brier")
REFERENCES = {
    "intensifier_budget_keys": "smac/intensifier/successive_halving.py:308-319",
    "pareto_call": "smac/intensifier/abstract_intensifier.py:599-605",
    "configuration_cost": "smac/utils/pareto_front.py:33-42",
    "arithmetic_mean": "smac/runhistory/runhistory.py:487-502",
}
def load(path):
    return json.loads(path.read_text())


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def collect(entry, root):
    d = root / entry["cell"]
    rows = [json.loads(line) for line in (d / "runs.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["status"] != "budget_stop"]
    if [r["rung"] for r in rows] != list(range(64)) or any(r["status"] != "ok" for r in rows):
        raise ValueError(f"Unexpected frozen rung coverage: {d}")
    history_file, = d.glob("smac/*/*/runhistory.json")
    saved = load(history_file)
    scenario = load(history_file.with_name("scenario.json"))
    if (scenario["seed"], scenario["min_budget"], scenario["max_budget"],
            scenario["deterministic"], scenario["instances"]) != (entry["seed"], 64, 512, True, None):
        raise ValueError(f"Unexpected frozen scenario: {history_file}")
    if not all(trial["status"] == 1 and trial["instance"] is None for trial in saved["data"]):
        raise ValueError(f"Unexpected saved SMAC trials: {history_file}")
    support, compact = None, []
    for r, trial in zip(rows, saved["data"], strict=True):
        if (saved["configs"][str(trial["config_id"])], trial["seed"], trial["budget"], trial["cost"]) != (
                r["config"], r["native_seed"], r["budget"], r["online_score"]) or r["online_score"] != r["raw_nll"]:
            raise ValueError(f"SMAC archive differs at {d}, rung {r['rung']}")
        ids, mistakes = heldout(d / r["artifact"] / "test_predictions.jsonl.gz", r["budget"])
        check_test_support(entry["task"], ids, support)
        support = ids
        compact.append({k:r[k] for k in ("rung", "config_id", "budget", "val_err_pp", "raw_brier", "cal_brier",
                                          "raw_nll", "native_seed", "config")} |
                       {"test_error_pp": 100 * sum(mistakes.values()) / len(ids)})
    return dict(cell=entry["cell"], archive=str(d), configspace=load(history_file.with_name("configspace.json")),
                rows=compact, native_rung=load(d / "search_summary.json")["native_rung"])


def tie_picks(rows):
    lowest = min(r["val_err_pp"] for r in rows)
    ties = [r for r in rows if r["val_err_pp"] == lowest]
    ranked = {
        "ve_latest": min(ties, key=lambda r: (-r["budget"], r["config_id"])),
        "ve_earliest": min(ties, key=lambda r: (r["budget"], r["config_id"])),
        "ve_raw_brier": min(ties, key=lambda r: (r["raw_brier"], r["config_id"], r["budget"])),
        "ve_cal_brier": min(ties, key=lambda r: (r["cal_brier"], -r["budget"], r["config_id"])),
        "all_cal_brier": min(rows, key=lambda r: (r["cal_brier"], -r["budget"], r["config_id"])),
    }
    return ranked, ties


def smac_picks(case, seed, output):
    from ConfigSpace import Configuration, ConfigurationSpace
    from smac import Scenario
    from smac.intensifier.hyperband import Hyperband
    from smac.runhistory import RunHistory

    space = ConfigurationSpace.from_serialized_dict(case["configspace"])
    scenario = Scenario(space, seed=seed, deterministic=True, min_budget=64, max_budget=512,
                        n_trials=10000, output_directory=output)
    history = RunHistory()
    engines = {mode: Hyperband(scenario, eta=2, incumbent_selection=mode) for mode in MODES}
    for engine in engines.values():
        engine.runhistory = history
    cfgs, by_cfg = {}, defaultdict(list)
    for row in case["rows"]:
        cid = row["config_id"]
        if cid not in cfgs:
            cfgs[cid] = Configuration(space, row["config"])
        cfg = cfgs[cid]
        by_cfg[cid].append(row)
        history.add(cfg, cost=row["raw_nll"], seed=row["native_seed"], budget=float(row["budget"]))
        for engine in engines.values():
            engine.update_incumbents(cfg)
    if len(history) != 64:
        raise ValueError(f"SMAC discarded a trial: {case['cell']}")
    reverse = {cfg: cid for cid, cfg in cfgs.items()}
    result = {}
    for mode, engine in engines.items():
        incumbent = engine.get_incumbent()
        cid = reverse[incumbent]
        kept = engine.get_instance_seed_budget_keys(incumbent)
        last = max(by_cfg[cid], key=lambda r: r["rung"])
        if last["budget"] != max(r["budget"] for r in by_cfg[cid]):
            raise ValueError(f"Nonmonotone budgets in {case['cell']} config {cid}")
        result[mode] = pick(last) | dict(
            observed_budgets=[r["budget"] for r in by_cfg[cid]], cost_budgets=sorted(int(k.budget) for k in kept),
            comparison_cost=history.average_cost(incumbent, kept))
        if mode == "any_budget":
            expected = fmean(r["raw_nll"] for r in by_cfg[cid])
            if abs(expected-result[mode]["comparison_cost"]) > 1e-12:
                raise ValueError(f"Any-budget aggregation mismatch in {case['cell']}")
    return result


def pick(r):
    return {k:r[k] for k in ("rung", "config_id", "budget", "val_err_pp", "test_error_pp")}


def check_anchor(name, actual, frozen, cases):
    if not all(actual[k] == frozen[k] for k in ("rung", "config_id", "budget", "test_error_pp")):
        raise ValueError(f"{name} anchor mismatch: {cases['cell']}; actual={actual}; frozen={frozen}; "
                         f"recorded rung={cases['rows'][frozen['rung']]}")


def audit(rollup, output, roots, compact):
    begin = perf_counter()
    if version("smac") != "2.4.1":
        raise ValueError("SMAC must be 2.4.1")
    source = load(rollup)["results"]
    entries = [r for r in source if r["monitor"] == "raw_nll"]
    if len(entries) != 18 or len({r["cell"] for r in entries}) != 18:
        raise ValueError("Expected 18 unique raw-NLL archives")
    archives = {}
    for path in compact:
        for case in load(path)["cases"]:
            if case["cell"] in archives:
                raise ValueError(f"Duplicate compact history: {case['cell']}")
            archives[case["cell"]] = case
    blocks = defaultdict(dict)
    for r in source:
        blocks[r["seed"], r["model"], r["task"]][r["monitor"]] = r
    report_rows = {}
    with logging_disabled():
        for r in entries:
            cell = r["cell"]
            if cell in archives:
                case = archives[cell]
            else:
                match = [root for root in roots if (root / cell / "runs.jsonl").is_file()]
                if len(match) != 1:
                    raise ValueError(f"Expected one raw archive for {cell}")
                case = collect(r, match[0])
            chosen, ties = tie_picks(case["rows"])
            ref = r["all_evaluated"]["picks"]
            check_anchor("VE", chosen["ve_latest"], ref["val_err_pp"], case)
            check_anchor("All+Brier", chosen["all_cal_brier"], ref["cal_brier"], case)
            smac = smac_picks(case, r["seed"], output)
            check_anchor("SMAC native", smac[MODES[0]], r["native"], case)
            if case["native_rung"] != r["native"]["rung"]:
                raise ValueError(f"Native summary differs from rollup: {cell}")
            offline_raw = min(case["rows"], key=lambda x:(x["raw_nll"], -x["budget"], x["config_id"]))
            check_anchor("All+raw NLL", offline_raw, ref["raw_nll"], case)
            report_rows[cell] = dict(
                picks={k:pick(v) for k,v in chosen.items()}, min_ve_tie_rungs=[x["rung"] for x in ties],
                smac=smac, offline_raw=pick(offline_raw), archive=case["archive"])
    rr = list(report_rows.values())
    offsets = tuple((rule, RULES[-1]) for rule in RULES[:-1]) + (
        ("ve_latest", "ve_cal_brier"), ("ve_cal_brier", "all_cal_brier"))

    def paired(a,b):
        def difference(group):
            picks = report_rows[group["raw_nll"]["cell"]]["picks"]
            return picks[a]["test_error_pp"]-picks[b]["test_error_pp"]
        return paired_stats(blocks, difference)

    seq = [len(v["min_ve_tie_rungs"]) for v in rr]
    tied = [n for n in seq if n > 1]
    tie_summary = dict(with_ties=len(tied), all_size=dict(median=median(seq), min=min(seq), max=max(seq)),
                       only_non_singletons=dict(median=median(tied), min=min(tied), max=max(tied)) if tied else None,
                       latest_vs_earliest_changed=sum(v["picks"]["ve_latest"]["rung"] !=
                                                     v["picks"]["ve_earliest"]["rung"] for v in rr),
                       all_cal_brier_in_min_ve=sum(v["picks"]["all_cal_brier"]["rung"] in
                                                   v["min_ve_tie_rungs"] for v in rr))
    stats = dict(ve_means={k:fmean(v["picks"][k]["test_error_pp"] for v in rr) for k in RULES},
                 paired={a+" minus "+b:paired(a,b) for a,b in offsets},
                 tie_summary=tie_summary, native_checks=len(rr),
                 smac_means={k:fmean(v["smac"][k]["test_error_pp"] for v in rr) for k in MODES},
                 offline_raw_mean=fmean(v["offline_raw"]["test_error_pp"] for v in rr),
                 any_budget_vs_offline_raw={
                     k:sum(v["smac"]["any_budget"][k] != v["offline_raw"][k] for v in rr)
                     for k in ("rung", "config_id")})
    elapsed = perf_counter()-begin
    data = dict(stats=stats, cells=report_rows, source=REFERENCES, smac_version=version("smac"),
                wall_s=elapsed)
    dump(output / "incumbent_and_ties.json", data)


def logging_disabled():
    from contextlib import contextmanager

    @contextmanager
    def suppress():
        old = logging.root.manager.disable
        logging.disable(logging.INFO)
        try:
            yield
        finally:
            logging.disable(old)
    return suppress()



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--root", type=Path, action="append", default=[])
    p.add_argument("--compact", type=Path, action="append", default=[])
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    audit(a.reference, a.out, a.root, a.compact)
    print(a.out / "incumbent_and_ties.json")


def heldout(path, budget):
    support, errors = {}, {}
    for r in jsonl(path):
        key, gold, values = r["id"], r["gold"], r["option_logprobs"]
        if key in support or r["step"] != budget or r["split"] != "test":
            raise ValueError(f"duplicate or mismatched held-out row: {path}")
        pred = max(range(len(values)), key=values.__getitem__)
        if pred != r["prediction"]:
            raise ValueError(f"archived argmax mismatch: {path}")
        support[key] = (gold, len(values))
        errors[key] = pred != gold
    return support, errors


def check_test_support(task, observed, reference):
    if len(observed) != EXPECTED_TEST[task] or (reference is not None and observed != reference):
        raise ValueError(f"test support changed for {task}: {len(observed)} rows")


if __name__ == "__main__":
    main()
