"""Build paper number inputs from typed interval and experiment summaries."""

from argparse import ArgumentParser
import csv
import gzip
import json
from pathlib import Path
from statistics import fmean


def load(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def at(rows, **criteria):
    row, = [r for r in rows if all(r[k] == v for k, v in criteria.items())]
    return row


def interval(row):
    return [round(float(row[k]), 3) for k in ("mean", "lo95", "hi95")]


def mean_cap_error(path):
    with gzip.open(path, "rt", newline="") as stream:
        values = [float(r["test_err_pp"]) for r in csv.DictReader(stream) if int(r["epoch"]) == 20]
    if len(values) != 720:
        raise ValueError("Expected one final error for each fixed-pool vision trajectory.")
    return fmean(values)


def build(args):
    matched, scale, wd = map(load, (args.matched, args.scale, args.weight_decay))
    pairs = []
    props = ("t_raw", "cap", "early", "raw_NLL_minus_cap_pp", "beta_star")
    for p in matched["paired_vs_n2000"]:
        pairs.append({k:p[k] for k in ("model", "recipe", "seed")} |
                     {arm:{k:p[arm][k] for k in props} for arm in ("n2000", "n45000")})
    if len(pairs) != 8:
        raise ValueError("Expected eight full matched-update pairs.")
    cert = {arm: [r[arm] for r in pairs] for arm in ("n2000", "n45000")}
    long = [r for r in scale["rows"] if r["task"] == "cifar100" and r["n_train"] == 45000]
    cert["repeat"] = [{"cap":r["actual_updates"], "early":r["picks"]["fixed_epoch"]["raw_NLL"] < r["actual_updates"],
                       "beta_star":{str(r["actual_updates"]):r["validation"][-1]["beta_star"]}} for r in long]
    regimes = {}
    for name, arm, count, epochs in (("repeat_2k","n2000","2,000",20),
                                     ("fresh","n45000","40,320",1),
                                     ("repeat_45k","repeat","45,000",20)):
        records = cert[arm]
        if len(records) != 8:
            raise ValueError("Expected eight records per CIFAR arm.")
        steps, = {r["cap"] for r in records}
        betas = [r["beta_star"][str(steps)] for r in records]
        regimes[name] = dict(examples=count, passes=epochs, updates=steps,
                             early=f"{sum(r['early'] for r in records)}/{len(records)}",
                             beta_final=[round(min(betas),2), round(max(betas),2)])
    ablation = []
    for task, name in (("dtd","DTD"), ("cars","Stanford Cars")):
        for recipe, label, default in (("full","full fine-tuning",.05), ("lora","LoRA",.01)):
            values = []
            for decay in (0.0, default, .1, .3):
                rows = [r["means"]["raw_NLL_penalty_pp"] for r in wd["tables"]
                        if (r["task"],r["recipe"],r["wd"]) == (task,recipe,decay)]
                if len(rows) != 2:
                    raise ValueError(f"Missing paired backbones: {task}/{recipe}/{decay}")
                values.append(round(fmean(rows),2))
            ablation.append([f"{name}, {label}", values])
    summary = csv_rows(args.final)
    decomp = {}
    for rule, source in (("raw_nll","nll"), ("error","error"), ("ts_nll","xfit_temperature_nll"), ("brier","brier")):
        get = lambda m: interval(at(summary, monitor=source, metric=m))
        total, lo, hi = get("total_vs_cap_policy_pp")
        decomp[rule] = dict(test_error=get("test_error_pp")[0], time=get("time_penalty_pp")[0],
                            config=get("configuration_penalty_pp")[0], total=total, ci=[lo,hi])
    low = csv_rows(args.low_validation)
    tie = [dict(n=n, brier_minus_earliest=interval(at(low, requested_n=str(n), outcome="selected_config_delta_pp",
                                                     contrast="brier_minus_earliest")),
                latest_minus_earliest=interval(at(low, requested_n=str(n), outcome="selected_config_delta_pp",
                                                   contrast="error_then_latest_then_ts_minus_earliest")))
           for n in (100,250,500,1000)]
    learning_rates = load(args.proposal_summary)["learning_rates"]
    lr = {f"{short}_{key}": at(learning_rates, proposer=pr, monitor=monitor)["new_config_t_ge_20"]["median_lr"]
          for short, pr in (("smac","smac_rf"),("tpe","optuna_tpe"))
          for key, monitor in (("raw","raw_NLL"),("err","val_error"))}
    args.output.mkdir(parents=True, exist_ok=True)
    outputs = {
        "cifar_repetition_matched.json": {"pairs":pairs},
        "cifar_regimes_and_baselines.json": dict(
            matched_update_tables=matched["tables"], training_scale_tables=scale["tables"],
            vision_single_run_final_error_pp=mean_cap_error(args.vision_states)),
        "mechanism_summary.json": dict(final_return_decomposition=decomp, small_validation_comparison=tie,
                                        cifar_regimes=regimes, learning_rate_shift=lr,
                                        weight_decay_sweep=dict(rows=ablation)),
    }
    for name, data in outputs.items():
        (args.output/name).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ("matched","scale","weight-decay","final","low-validation","proposal-summary","vision-states","output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
