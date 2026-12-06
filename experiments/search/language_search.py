"""SMAC random-forest search with Hyperband and validation-only feedback."""

from collections import Counter
import argparse
import json
from tempfile import TemporaryDirectory
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from ConfigSpace import Categorical, Configuration, ConfigurationSpace, Float
from smac import MultiFidelityFacade, Scenario
from smac.runhistory.dataclasses import TrialValue

HERE = Path(__file__).resolve().parent

def runner_cli(model, task, cfg, cap, output, steps, *extra, seed=0, snapshot, splits, eval_tokens):
    return [sys.executable, "-u", str(HERE / "language_rung.py"), "--model", model, "--task", task,
            "--lr", str(cfg["lr"]), "--weight-decay", str(cfg["wd"]), "--rank", str(cfg["rank"]),
            "--dropout", str(cfg["dropout"]), "--alpha-ratio", str(cfg["alpha_ratio"]),
            "--snapshot", str(snapshot), "--splits", str(splits), "--seed", str(seed), "--cap", str(cap), "--output", str(output), "--eval-test",
            "--train-microbatch-tokens", "1024", "--eval-microbatch-tokens", str(eval_tokens),
            "--score-microbatch-tokens", "512", "--eval-steps", *map(str, steps), *extra]

def jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f]

BUDGET = 10_000
CAP = 512
PENALTY = 1_000.
RULES = ("raw_nll", "val_err_pp", "raw_brier", "cal_nll", "cal_brier")


def config_key(config):
    return tuple(sorted(config.items()))


def config_values(config):
    return {k: int(v) if k == "rank" else float(v) for k, v in config.items()}


def make_facade(path, lr_max, seed=0, design_seed=1):
    # Keep the shared initial design separate from SMAC's random challenger stream.
    cs = ConfigurationSpace(seed=design_seed, space={"lr": Float("lr", (1e-5, lr_max), log=True),
                           "wd": Float("wd", (1e-5, 1e-1), log=True),
                           "rank": Categorical("rank", [4, 8, 16, 32]), "dropout": Float("dropout", (0., .25)),
                           "alpha_ratio": Float("alpha_ratio", (.5, 4.))})
    initial = [config_values(c) for c in cs.sample_configuration(4)]
    scenario = Scenario(cs, output_directory=path, seed=seed, deterministic=True, min_budget=64,
                        max_budget=CAP, n_workers=1, n_trials=10_000)
    design = MultiFidelityFacade.get_initial_design(scenario, n_configs=0,
                                                    additional_configs=[Configuration(cs, c) for c in initial])
    hb = MultiFidelityFacade.get_intensifier(scenario, eta=2)
    facade = MultiFidelityFacade(scenario, None, initial_design=design, intensifier=hb, overwrite=False)
    return facade, hb, initial


def scratch_bytes(scratch):
    return sum(p.stat().st_blocks * 512 for p in scratch.iterdir())


def ties(hb, config, budget, latest):
    for (bracket, stage), groups in hb._tracker.items():
        for _, configs in groups:
            if config not in configs or hb._budgets_in_stage[bracket][stage] != budget:
                continue
            result = dict(bracket=bracket, stage=stage)
            if stage == 0 or any(latest.get(config_key(c), {}).get("budget", 0) == budget for c in configs):
                return result
            prev_budget = hb._budgets_in_stage[bracket][stage-1]
            # The prior group is removed on promotion; the caller saves its order before ask().
            return dict(result, previous_budget=prev_budget)
    raise RuntimeError("SMAC asked for a budget outside the active bracket")


def cutoff(hb, stage, groups, latest):
    bracket, idx = stage["bracket"], stage["stage"]
    for b, s, configs in groups:
        if b != bracket or s != idx - 1:
            continue
        rows = [latest.get(config_key(c), {}) for c in configs]
        if not rows or any(r.get("budget") != stage["previous_budget"] for r in rows):
            continue
        n = hb._n_configs_in_stage[bracket][idx]
        values = sorted(r.get("val_err_pp", PENALTY) for r in rows)
        if 0 < n < len(values):
            frequency = Counter(values)
            return dict(candidates=len(values), keep=n, distinct=len(frequency),
                        equal_cutoff=values[n-1] == values[n] and values[n] < PENALTY,
                        cutoff_pp=values[n-1])
    return None


def score_key(monitor):
    if monitor == "val_error":
        return "val_err_pp"
    if monitor not in ("raw_nll", "cal_nll", "cal_brier"):
        raise ValueError(f"unknown search monitor: {monitor}")
    return monitor


def run_search(monitor, lr_max, out, scratch, dry=False, *, model, snapshot, splits, eval_tokens, smoke_rungs=0,
               task="arc_challenge", seed=0, design_seed=1,
               summary_name="search_summary.json", gzip_predictions=False):
    begin = perf_counter()
    score = score_key(monitor)
    facade, hb, design = make_facade(out / "smac", lr_max, seed, design_seed)
    design_path = out / "initial_design.tmp"
    design_path.write_text(json.dumps(design, indent=2))
    design_path.replace(out / "initial_design.json")
    key_id, latest, active, failed = {}, {}, {}, set()
    used = trained = peak = 0
    history = []
    with (out / "runs.jsonl").open("x", buffering=1) as log:
        for trial in range(10_000):
            if smoke_rungs and len(history) == smoke_rungs:
                return dict(status="smoke_complete", scheduled_steps=used, rungs=len(history),
                            wall_s=perf_counter()-begin)
            groups = [(b, s, tuple(cfgs)) for (b, s), pairs in hb._tracker.items() for _, cfgs in pairs]
            info = facade.ask()
            key = config_key(info.config)
            cfg_id = key_id.get(key, len(key_id))
            budget = int(info.budget)
            previous = latest.get(key, {}).get("budget", 0)
            delta = budget - previous
            if not 0 < delta <= CAP:
                raise RuntimeError(f"invalid fidelity increment: {previous} -> {budget}")
            if used + delta > BUDGET:
                log.write(json.dumps(dict(status="budget_stop", intended_steps=delta,
                                          scheduled_steps=used, budget=budget, config_id=cfg_id)) + "\n")
                break
            key_id[key] = cfg_id
            stage = ties(hb, info.config, budget, latest)
            if "previous_budget" in stage:
                stage["validation_error_cutoff"] = cutoff(hb, stage, groups, latest)
            keys = {config_key(c) for pairs in hb._tracker.values() for _, configs in pairs for c in configs}
            for k in active.keys() - (keys | {key}):
                active.pop(k).unlink(missing_ok=True)
            started = perf_counter()
            used += delta
            before = active.pop(key, None)
            out_name = f"rung-{trial:03d}-c{cfg_id:03d}-s{budget}"
            row = dict(rung=trial, config_id=cfg_id, config=config_values(info.config), origin=info.config.origin,
                       native_seed=int(info.seed), budget=budget, from_step=previous, scheduled_steps=used,
                       artifact=out_name, **stage)
            if dry:
                scores = {k: (cfg_id % 4) * .25 + i for i, k in enumerate(RULES)}
                row.update(status="ok", actual_increment=delta, **scores)
                if budget < CAP:
                    if before:
                        before.unlink()
                    path = scratch / f"{cfg_id}.pt"
                    path.touch()
                    active[key] = path
                elif before:
                    before.unlink()
                if len(active) > 8:
                    raise RuntimeError(f"unexpected live checkpoint count: {len(active)}")
            elif key in failed:
                row.update(status="diverged_prior", actual_increment=0)
            else:
                path = scratch / f"{cfg_id}-s{budget}.pt"
                extra = ["--stop", str(budget), "--archive-test-only"]
                if gzip_predictions:
                    extra.append("--gzip-predictions")
                if before:
                    extra += ["--resume", str(before), "--consume-resume"]
                if budget < CAP:
                    extra += ["--save", str(path)]
                args = runner_cli(model, task, row["config"], CAP, out / out_name, [budget],
                                  *extra, seed=seed, snapshot=snapshot, splits=splits, eval_tokens=eval_tokens)
                with (out / (out_name + ".log")).open("x") as f:
                    rc = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT).returncode
                rows = jsonl(out / out_name / "metrics.jsonl")
                if rc == 0 and rows[-1]["status"] == "complete":
                    score_row = next(r for r in rows if "raw_nll" in r)
                    if "test_err_pp" in score_row or "test_predictions" in score_row:
                        raise RuntimeError("held-out results unexpectedly reached the search runner")
                    row.update(score_row, status="ok", actual_increment=delta)
                    if budget < CAP:
                        active[key] = path
                elif rc == 3 and rows[-1]["status"] == "diverged":
                    failed.add(key)
                    row.update(status="diverged", actual_increment=rows[-1]["step"] - previous,
                               reason=rows[-1]["reason"])
                else:
                    raise RuntimeError(f"{out_name} runner exit {rc}: {rows[-1:]}")
            trained += row["actual_increment"]
            peak = max(peak, scratch_bytes(scratch))
            row.update(actual_trained_steps=trained, seconds=perf_counter()-started, peak_scratch_bytes=peak)
            row["online_score"] = row.get(score, PENALTY)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            history.append(row)
            latest[key] = row
            facade.tell(info, TrialValue(cost=row["online_score"], time=row["seconds"]))
        else:
            raise RuntimeError("did not encounter native budget stop")
    native = hb.get_incumbent()
    caps = sum(r["budget"] == CAP for r in history)
    if (used, len(history), caps) != (9984, 64, 10):
        raise RuntimeError(f"unexpected budget structure {(used, len(history), caps)}")
    original = latest[config_key(native)]["rung"]
    actual_caps = sum(r["budget"] == CAP and r["status"] == "ok" for r in history)
    summary = dict(monitor=monitor, scheduled_steps=used, actual_trained_steps=trained, rungs=len(history),
                   cap_attempts=caps, cap_completed=actual_caps, unique_configs=len(key_id),
                   divergent_configs=len(failed), finite_rungs=sum(r["status"] == "ok" for r in history),
                   native_rung=original, peak_scratch_bytes=peak, wall_s=perf_counter()-begin)
    (out / summary_name).write_text(json.dumps(summary, indent=2))
    print(json.dumps(dict(event="search_complete", **summary)), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("Qwen/Qwen3-4B", "microsoft/Phi-4-mini-instruct"), required=True)
    p.add_argument("--task", choices=("arc_challenge", "medqa", "openbookqa"), required=True)
    p.add_argument("--seed", type=int, choices=range(3), required=True)
    p.add_argument("--monitor", choices=("raw_nll", "cal_nll", "cal_brier", "val_error"), required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scratch", type=Path)
    p.add_argument("--eval-microbatch-tokens", type=int, default=2048)
    p.add_argument("--smoke-rungs", type=int, default=0)
    p.add_argument("--dry", action="store_true", help="Check the budget schedule without models or datasets.")
    a = p.parse_args()
    if version("smac") != "2.4.1" or version("ConfigSpace") != "1.2.2":
        p.error("This experiment uses SMAC 2.4.1 and ConfigSpace 1.2.2.")
    if a.smoke_rungs < 0 or a.eval_microbatch_tokens < 1:
        p.error("Invalid smoke or microbatch setting.")
    a.out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="search-", dir=a.scratch or a.out) as folder:
        result = run_search(a.monitor, 5e-4, a.out, Path(folder), a.dry,
                            model=a.model, task=a.task, seed=a.seed, design_seed=100+a.seed,
                            snapshot=a.snapshot, splits=a.splits, eval_tokens=a.eval_microbatch_tokens,
                            smoke_rungs=a.smoke_rungs, gzip_predictions=True, summary_name="search_summary.json")
    if a.smoke_rungs:
        (a.out/"smoke.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
