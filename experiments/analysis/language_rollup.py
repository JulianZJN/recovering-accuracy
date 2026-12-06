"""Rescore language search archives and reproduce paired paper statistics."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import gzip
from itertools import product
import json
from pathlib import Path
import random

from search_stats import LM_MONITORS as MONITORS, paired_stats

RULES = ("raw_nll", "raw_brier", "cal_nll", "cal_brier", "val_err_pp")
EXPECTED_TEST = {"arc_challenge": 800, "openbookqa": 496, "medqa": 800}
MODELS = ("Qwen/Qwen3-4B", "microsoft/Phi-4-mini-instruct")
TASKS = ("arc_challenge", "openbookqa", "medqa")


@dataclass(frozen=True)
class Cell:
    seed: int
    model: str
    task: str
    monitor: str

    @property
    def name(self):
        prefix = "qwen" if self.model == MODELS[0] else "phi"
        return f"seed{self.seed}/{prefix}-{self.task}-{self.monitor}"


def matrix():
    return [Cell(*key) for key in product(range(3), MODELS, TASKS, MONITORS)]


def jsonl(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f:
        return [json.loads(line) for line in f]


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


def oracle(support, by_rung):
    strata = defaultdict(list)
    for key in sorted(support):
        strata[support[key][0]].append(key)
    rng = random.Random(0)
    folds = [[], []]
    offset = 0
    for _, keys in sorted(strata.items()):
        rng.shuffle(keys)
        for f in (0, 1):
            folds[f].extend(keys[(f + offset) % 2::2])
        offset = (offset + len(keys)) % 2
    def wrong(rung, keys):
        return sum(by_rung[rung][key] for key in keys)
    picks = [min(by_rung, key=lambda rung: (wrong(rung, keys), rung)) for keys in folds]
    cf = 100 * sum(wrong(picks[f], folds[1-f]) for f in (0, 1)) / len(support)
    naive = min(by_rung, key=lambda rung: (wrong(rung, support), rung))
    return dict(test_n=len(support), half_sizes=[len(x) for x in folds], crossfit_oracle_pp=cf,
                crossfit_selected_rungs=picks, naive_oracle_pp=100 * wrong(naive, support)/len(support),
                naive_rung=naive)


def check_test_support(task, observed, reference):
    if len(observed) != EXPECTED_TEST[task] or (reference is not None and observed != reference):
        raise ValueError(f"test support changed for {task}: {len(observed)} rows")


def tail(path, step):
    import numpy as np
    from scipy.special import logsumexp
    from archive_scores import centered, fit_beta, split_folds

    rows = jsonl(path)
    gold = np.array([r["gold"] for r in rows])
    if len({r["id"] for r in rows}) != len(rows) or any(r["split"] != "val" or r["step"] != step for r in rows):
        raise ValueError(f"invalid validation support: {path}")
    logits, valid, truth = centered([(r["option_logprobs"], r["gold"]) for r in rows])
    fold = split_folds(gold)
    nll = np.empty(len(rows), dtype=np.float64)
    for held in (0, 1):
        keep = fold == held
        beta = fit_beta(logits[~keep], valid[~keep], truth[~keep])
        scaled = np.where(valid[keep], beta * logits[keep], -np.inf)
        nll[keep] = logsumexp(scaled, axis=1) - beta * truth[keep]
    wrong = np.array([r["prediction"] != r["gold"] for r in rows])
    hard = wrong & (nll > -np.log(.05))
    return dict(n=len(rows), errors=int(wrong.sum()), errors_p_true_lt_05=int(hard.sum()),
                tail_nll_per_example=float(nll[hard].sum()/len(rows)),
                support={r["id"]: (r["gold"], len(r["option_logprobs"])) for r in rows})


def audit(cell, directory, hardware):
    summary = json.loads((directory / "search_summary.json").read_text())
    design = json.loads((directory / "initial_design.json").read_text())
    rows = [r for r in jsonl(directory / "runs.jsonl") if r["status"] != "budget_stop"]
    if (summary["scheduled_steps"], len(rows), summary["cap_attempts"]) != (9984, 64, 10):
        raise ValueError(f"Incomplete search: {directory}")
    finite = [r for r in rows if r["status"] == "ok"]
    support, errors = None, {}
    for r in finite:
        s, e = heldout(directory / r["artifact"] / "test_predictions.jsonl.gz", r["budget"])
        check_test_support(cell.task, s, support)
        support = s
        errors[r["rung"]] = e

    def describe(selected):
        if selected is None:
            return None
        index = selected["rung"]
        return dict(rung=index, budget=selected["budget"], config_id=selected["config_id"],
                    lr=selected["config"]["lr"], test_error_pp=100*sum(errors[index].values())/len(support))

    def retained(eligible):
        if not eligible:
            return None
        chosen = {rule: min(eligible, key=lambda r: (r[rule], r["config_id"], r["budget"])
                            if rule == "raw_brier" else (r[rule], -r["budget"], r["config_id"])) for rule in RULES}
        opt = oracle(support, {r["rung"]: errors[r["rung"]] for r in eligible})
        picks = {k: describe(r) for k, r in chosen.items()}
        regret = {k: r["test_error_pp"] - opt["crossfit_oracle_pp"] for k, r in picks.items()}
        a, b = chosen["cal_nll"], chosen["cal_brier"]
        mechanism = None
        if a["rung"] != b["rung"]:
            tails = [tail(directory / r["artifact"] / "predictions.jsonl.gz", r["budget"]) for r in (a, b)]
            if tails[0].pop("support") != tails[1].pop("support"):
                raise ValueError(f"validation support changed in {cell.name}")
            mechanism = dict(zip(("cal_nll", "cal_brier"), tails))
        return dict(picks=picks, oracle=opt, regret_pp=regret, mechanism=mechanism)

    native = describe(next((r for r in finite if r["rung"] == summary["native_rung"]), None))
    all_retained = retained(finite)
    if native and all_retained:
        all_retained["regret_pp"]["native"] = native["test_error_pp"] - all_retained["oracle"]["crossfit_oracle_pp"]
    return dict(cell=cell.name, seed=cell.seed, model=cell.model, task=cell.task, monitor=cell.monitor, hardware=hardware,
                initial_design=design, training=summary, native=native, all_evaluated=all_retained,
                cap_only=retained([r for r in finite if r["budget"] == 512]))


def error(entry, rule, retained="all_evaluated"):
    if rule == "native":
        selected = entry["native"]
    else:
        archive = entry[retained]
        selected = archive["picks"][rule] if archive else None
    return selected["test_error_pp"] if selected else None


def difference(a, b):
    return None if a is None or b is None else a-b


def contrast(block, monitor, rule):
    return difference(error(block[monitor], rule), error(block["raw_nll"], rule))


def archive_reselection_stats(blocks):
    def vs_native(retained, rule, reference):
        return paired_stats(blocks, lambda b: difference(
            error(b["raw_nll"], rule, retained), error(b[reference], "native")))

    return {
        "within_raw_nll": {
            support: {r: vs_native(support, r, "raw_nll") for r in RULES}
            for support in ("all_evaluated", "cap_only")
        },
        "versus_new_search": {
            support: {m: vs_native(support, "val_err_pp" if m == "val_error" else m, m)
                      for m in MONITORS[1:]}
            for support in ("all_evaluated", "cap_only")
        },
    }


def archive_decomposition(block, monitor, rule):
    a, b = block["raw_nll"], block[monitor]
    native = difference(error(a, "native"), error(b, "native"))
    common = difference(error(a, rule), error(b, rule))
    if native is None or common is None:
        return None
    oa, ob = [e["all_evaluated"]["oracle"]["crossfit_oracle_pp"] for e in (a, b)]
    return dict(native_gap_pp=native, return_effect_pp=native-common, common_gap_pp=common,
                crossfit_oracle_gap_pp=oa-ob, common_regret_gap_pp=common-(oa-ob))


def interaction(entry):
    both = [difference(error(entry, "cal_nll", r), error(entry, "cal_brier", r))
            for r in ("all_evaluated", "cap_only")]
    return dict(all_evaluated_pp=both[0], cap_only_pp=both[1], change_pp=difference(*both))


def summarize(results):
    by_name = {r["cell"]: r for r in results}
    plan = matrix()
    if len(results) != len(plan) or set(by_name) != {c.name for c in plan}:
        raise ValueError("Expected one complete result per planned search")
    results = [by_name[c.name] for c in plan]
    blocks = defaultdict(dict)
    for r in results:
        r["retention_interaction"] = interaction(r)
        blocks[r["seed"], r["model"], r["task"]][r["monitor"]] = r
    if any(len({r["hardware"] for r in arms.values()}) != 1 for arms in blocks.values()):
        raise ValueError("Paired block mixes hardware")
    groups = {"overall": lambda key: True}
    groups.update({m: lambda key, m=m: key[1] == m for m in sorted(MODELS)})
    groups.update({t: lambda key, t=t: key[2] == t for t in sorted(TASKS)})
    return dict(planned=len(plan), complete=len(results), complete_blocks=len(blocks), missing=[],
                yielded_attempts=[], results=results,
                paired_contrasts={label: {monitor: {rule: paired_stats(
                    blocks, lambda b: contrast(b, monitor, rule), keep) for rule in ("native", *RULES)}
                    for monitor in MONITORS[1:]} for label, keep in groups.items()},
                decomposition=[dict(seed=key[0], model=key[1], task=key[2], comparison={
                    monitor: {rule: archive_decomposition(b, monitor, rule) for rule in RULES}
                    for monitor in MONITORS[1:]}) for key, b in sorted(blocks.items())],
                archive_reselection=archive_reselection_stats(blocks))


def audit_entry(item):
    return audit(*item)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", action="append", default=[], metavar="HARDWARE=ROOT")
    p.add_argument("--shard", type=Path, action="append", default=[])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--partial", action="store_true", help="Save a local archive subset for later merging.")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    jobs = []
    for archive in args.archive:
        hardware, root = archive.split("=", 1)
        for cell in matrix():
            directory = Path(root) / cell.name
            if (directory / "search_summary.json").is_file():
                jobs.append((cell, directory, hardware))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(audit_entry, jobs))
    for shard in args.shard:
        rows.extend(json.loads(shard.read_text())["results"])
    if not rows or len(rows) != len({r["cell"] for r in rows}):
        p.error("Expected nonempty, disjoint archives")
    output = dict(results=rows) if args.partial else summarize(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
