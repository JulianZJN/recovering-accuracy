#!/usr/bin/env python3
"""One search per worker; only the two selected checkpoints use final evaluation data."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import time
from importlib.metadata import version
from pathlib import Path

import torch
from ConfigSpace import Configuration, ConfigurationSpace, Float, OrdinalHyperparameter
from smac import MultiFidelityFacade, Scenario
from smac.main.config_selector import ConfigSelector
from smac.runhistory.dataclasses import TrialValue

from vision_model import BACKBONES, CAPS, Vision


MONITORS = ("raw_NLL", "val_error", "Brier")
FIELDS = ("status", "config_id", "config", "origin", "native_trial", "native_seed",
          "requested_budget", "ceil_epoch", "previous_epoch", "trained_epochs",
          "cumulative_trained_epochs", "surrogate_budgets", "seconds", "checkpoint",
          "raw_NLL", "val_error", "Brier", "ECE", "error")


def write_json(path, object_):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(object_, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def cells():
    for task, backbone, pair_seed in itertools.product(CAPS, BACKBONES, range(3)):
        proposers = ("smac_rf", "random_sh", "optuna_tpe") if task == "dtd" else ("smac_rf", "random_sh")
        for proposer, monitor in itertools.product(proposers, MONITORS):
            yield dict(dataset=task, backbone=backbone, seed=pair_seed, training_seed=pair_seed,
                       proposer=proposer, monitor=monitor)


def space(seed):
    cs = ConfigurationSpace(seed=seed)
    cs.add([Float("lr", (3e-5, 3e-3), log=True), Float("weight_decay", (1e-5, 1e-1), log=True),
            OrdinalHyperparameter("lora_r", [4, 8, 16, 32]), Float("lora_dropout", (0.0, 0.25)),
            Float("head_lr_mult", (0.5, 5.0), log=True)])
    return cs


def config_dict(config):
    return {k: v.item() if hasattr(v, "item") else v for k, v in dict(config).items()}


def config_id(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


class RandomSelector(ConfigSelector):
    """Replace proposals only; use SMAC's exact same native Hyperband intensifier."""

    def __iter__(self):
        seen = set()
        for config in self._initial_design_configs:
            seen.add(config)
            yield config
        while True:
            config = self._scenario.configspace.sample_configuration()
            if config not in seen:
                config.origin = "Random-SH"
                seen.add(config)
                yield config


class Search:
    def __init__(self, cell, args, out, writer, stream):
        self.cell, self.out, self.writer, self.stream = cell, out, writer, stream
        self.args = args
        self.cap = 5 if args.pilot else 20
        self.limit = 40 if args.pilot else 400
        self.cs = space(cell["seed"])
        warmup_space = space(cell["seed"] + 10000)
        self.initial = [config_dict(config) for config in warmup_space.sample_configuration(4)]
        self.history = []
        self.used = 0
        self.stop = None
        self.model = None
        self.monitor = cell["monitor"]

    def log(self, row):
        self.writer.writerow(row)
        self.stream.flush()
        print(json.dumps(row, allow_nan=False), flush=True)

    def rung(self, config, budget, **native):
        trial = native.get("native_trial")
        key = config_id(config)
        # Optuna starts a new trajectory for each trial, even at duplicate parameter values.
        if self.cell["proposer"] == "optuna_tpe":
            key = f"{key}-{trial}"
        track = [r for r in self.history if r["config_id"] == key]
        prior = max(track, key=lambda r: r["ceil_epoch"], default=None)
        start = prior["ceil_epoch"] if prior else 0
        epoch = math.ceil(budget)
        delta = epoch - start
        if delta < 0:
            raise RuntimeError(f"Non-monotone fidelity for {key}: {start} -> {epoch}")
        info = dict(config_id=key, config=json.dumps(config, sort_keys=True),
                    requested_budget=budget, ceil_epoch=epoch, previous_epoch=start, **native)
        if self.used + delta > self.limit:
            self.stop = "next_native_rung_exceeds_epoch_cap"
            self.log(dict(info, status="budget_stop", trained_epochs=0,
                          cumulative_trained_epochs=self.used))
            return None
        ckpt = f"{key}-e{epoch}.pt"
        prior_ckpt = self.out / "weights" / prior["checkpoint"] if prior else None
        start_time = time.perf_counter()
        try:
            if delta:
                metrics = self.model.rung(config, epoch, self.cap, self.out / "weights" / ckpt,
                                          prior_ckpt, self.out / "weights" / f"{key}-opt.pt")
            else:
                ckpt = prior["checkpoint"]
                metrics = {name: prior[name] for name in (*MONITORS, "ECE")}
            if not all(map(math.isfinite, metrics.values())):
                raise RuntimeError(f"Non-finite validation metrics: {metrics}")
        except Exception as exc:
            self.log(dict(info, status="failed", cumulative_trained_epochs=self.used,
                          seconds=time.perf_counter() - start_time, error=repr(exc)))
            raise
        self.used += delta
        row = dict(info, status="ok", trained_epochs=delta, cumulative_trained_epochs=self.used,
                   seconds=time.perf_counter() - start_time, checkpoint=ckpt, **metrics)
        self.history.append(row)
        self.log(row)
        return row[self.monitor]

    def smac(self):
        scenario = Scenario(self.cs, output_directory=self.out / "smac", seed=self.cell["seed"],
                            deterministic=True, min_budget=2, max_budget=self.cap, n_workers=1,
                            n_trials=7 if self.args.pilot else 10000)
        selector = (RandomSelector(scenario) if self.cell["proposer"] == "random_sh"
                    else MultiFidelityFacade.get_config_selector(scenario))
        design = MultiFidelityFacade.get_initial_design(
            scenario, n_configs=0, additional_configs=[Configuration(self.cs, v) for v in self.initial])
        smac = MultiFidelityFacade(
            scenario, None, config_selector=selector, initial_design=design,
            intensifier=MultiFidelityFacade.get_intensifier(scenario, eta=2))
        for trial in range(scenario.n_trials):
            if self.used == self.limit:
                break
            info = smac.ask()
            cost = self.rung(config_dict(info.config), float(info.budget),
                             origin=info.config.origin, native_trial=trial, native_seed=info.seed,
                             surrogate_budgets=(json.dumps(selector._considered_budgets)
                                                if self.cell["proposer"] == "smac_rf" else ""))
            if cost is None:
                break
            smac.tell(info, TrialValue(cost=cost, time=self.history[-1]["seconds"]))
        incumbent = smac.intensifier.get_incumbent()
        if incumbent is None:
            raise RuntimeError("SMAC returned no incumbent")
        self.stop = self.stop or ("spent_epoch_cap" if self.used == self.limit else "native_trial_limit")
        key = config_id(config_dict(incumbent))
        return max((r for r in self.history if r["config_id"] == key), key=lambda r: r["requested_budget"])

    def optuna(self):
        import optuna

        name = "{dataset}-{backbone}-s{seed}".format(**self.cell)
        hb = optuna.pruners.HyperbandPruner(min_resource=2, max_resource=self.cap, reduction_factor=2)
        study = optuna.create_study(study_name=name, direction="minimize", pruner=hb,
                                    sampler=optuna.samplers.TPESampler(seed=self.cell["seed"]))
        for init in self.initial:
            study.enqueue_trial(init)
        # Initialize native brackets before requesting their first pruning rung.
        hb._try_initialization(study)
        while self.used < self.limit:
            trial = study.ask()
            config = dict(lr=trial.suggest_float("lr", 3e-5, 3e-3, log=True),
                          weight_decay=trial.suggest_float("weight_decay", 1e-5, 1e-1, log=True),
                          lora_r=trial.suggest_categorical("lora_r", [4, 8, 16, 32]),
                          lora_dropout=trial.suggest_float("lora_dropout", 0.0, 0.25),
                          head_lr_mult=trial.suggest_float("head_lr_mult", 0.5, 5.0, log=True))
            bracket = hb._get_bracket_id(study, trial)
            rung = 2 * (2 ** bracket)
            budgets = []
            while rung < self.cap:
                budgets.append(rung)
                rung *= 2
            for epoch in (*budgets, self.cap):
                try:
                    cost = self.rung(config, epoch, origin=f"optuna_bracket_{bracket}", native_trial=trial.number)
                except Exception:
                    study.tell(trial, state=optuna.trial.TrialState.FAIL)
                    raise
                if cost is None:
                    study.tell(trial, state=optuna.trial.TrialState.FAIL)
                    break
                trial.report(cost, epoch)
                if epoch == self.cap:
                    study.tell(trial, cost)
                elif trial.should_prune():
                    study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                    break
            if self.stop:
                break
        self.stop = self.stop or "spent_epoch_cap"
        write_json(self.out / "optuna_trials.json", [
            {"trial": t.number, "status": t.state.name, "params": t.params,
             "value": t.value, "intermediate_values": t.intermediate_values} for t in study.trials])
        return next(r for r in self.history
                    if r["native_trial"] == study.best_trial.number and r["ceil_epoch"] == self.cap)

    def summarize(self, native):
        matched = [r for r in self.history if r["requested_budget"] == self.cap]
        final_cap = min(matched, key=lambda r: (r[self.monitor], -r["native_trial"]), default=None)
        same = [r for r in self.history if r["config_id"] == native["config_id"]]
        latest = min(same, key=lambda r: (r["val_error"], -r["ceil_epoch"]))
        scores = {}
        selections = {}
        for policy, row in (("native_return", native), ("cap_only_same_history", final_cap)):
            if row is None:
                selections[policy] = None
                continue
            path = row["checkpoint"]
            if path not in scores:
                scores[path] = self.model.final(json.loads(row["config"]), self.out / "weights" / path)
            metrics, split = scores[path]
            selections[policy] = {"row": row, "final_metrics": metrics, "final_split": split}
        return {"status": "complete", "pilot": self.args.pilot, "cell": self.cell,
                "stop_reason": self.stop, "rungs": len(self.history), "actual_epochs": self.used,
                "epoch_cap": self.limit, "cap_survivors": len(matched),
                "distinct_weight_reloads_for_final": len(scores), "selections": selections,
                "error_then_latest_native_trajectory_val_only": latest}
