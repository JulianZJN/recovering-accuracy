"""Native result selection on a shared archived evaluation history."""

import logging
import json
from pathlib import Path
import re
import sys

import numpy as np


LIBRARIES = {
    "smac": ("smac", "SuccessiveHalving tell callback and get_incumbent; highest observed budget"),
    "optuna": ("optuna", "Study.best_trial; only complete cap objectives"),
    "ray": ("ray", "ExperimentAnalysis.get_best_trial(scope=last); includes stopped trials"),
    "syne": ("syne-tune", "ExperimentResult.best_config; all finite observed epoch reports"),
    "hpbandster": ("hpbandster", "Result.get_incumbent_id; cap reports only"),
    "dehb": ("dehb", "DEHB.tell/get_incumbents; best across evaluated rungs"),
    "neps": ("neural-pipeline-search", "SummaryWriter.collect; best across evaluated rungs"),
    "ax": ("ax-platform", "Client.get_best_parameterization(use_model_predictions=False); completed cap trials"),
}


def optuna(val, ends, events, rungs, folder, seed):
    import optuna as lib

    lib.logging.set_verbosity(lib.logging.WARNING)
    study = lib.create_study(direction="minimize", sampler=lib.samplers.RandomSampler(seed=seed))
    distribution = {"i": lib.distributions.IntDistribution(0, len(ends) - 1)}
    trials = []
    for i, step in enumerate(ends):
        intermediate = {ep: float(v) for ep, v in enumerate(val[i, :step], 1) if np.isfinite(v)}
        value = intermediate.get(val.shape[1])
        state = lib.trial.TrialState.COMPLETE if value is not None else lib.trial.TrialState.PRUNED
        trials.append(lib.trial.create_trial(params={"i": i}, distributions=distribution,
                                             state=state, value=value, intermediate_values=intermediate))
    study.add_trials(trials)
    return study.best_trial.params["i"], val.shape[1]


def smac(val, ends, events, rungs, folder, seed):
    from ConfigSpace import Configuration, ConfigurationSpace, Integer
    from smac import Scenario
    from smac.intensifier.successive_halving import SuccessiveHalving
    from smac.runhistory import RunHistory, TrialInfo, TrialValue

    space = ConfigurationSpace(seed=seed, space={"i": Integer("i", (0, len(ends) - 1))})
    scenario = Scenario(space, deterministic=True, min_budget=rungs[0], max_budget=rungs[-1],
                        output_directory=folder, seed=seed)
    runner = SuccessiveHalving(scenario, eta=2, max_incumbents=1,
                              incumbent_selection="highest_observed_budget", seed=seed)
    runner.runhistory = RunHistory()
    callback = runner.get_callback()
    pool = [Configuration(space, values={"i": i}) for i in range(len(ends))]
    last = {}
    for i, step, cost in events:
        info = TrialInfo(config=pool[i], seed=seed, budget=float(step))
        value = TrialValue(cost=float(val[i, step-1]), time=cost)
        runner.runhistory.add(config=info.config, cost=value.cost, time=value.time,
                              seed=info.seed, budget=info.budget)
        callback.on_tell_end(None, info, value)
        last[i] = step
    winner = int(runner.get_incumbent()["i"])
    return winner, last[winner]


def ray(val, ends, events, rungs, folder, seed):
    from ray.tune.analysis import ExperimentAnalysis
    from ray.tune.experiment import Trial

    trials = []
    for i, step in enumerate(ends):
        if not np.isfinite(val[i, step-1]):
            continue
        trial = Trial("archive", config={"i": i}, trial_id=f"{i:05d}", stub=True)
        trial.update_last_result({"trial_id": trial.trial_id, "training_iteration": int(step),
                                  "metric": float(val[i, step-1])})
        trial.set_status(Trial.TERMINATED)
        trials.append(trial)
    # get_best_trial uses native metric_analysis; no cluster or unrelated log fetch.
    analysis = ExperimentAnalysis.__new__(ExperimentAnalysis)
    analysis.trials = trials
    winner = analysis.get_best_trial(metric="metric", mode="min", scope="last")
    return int(winner.config["i"]), winner.last_result["training_iteration"]


def syne(val, ends, events, rungs, folder, seed):
    import pandas as pd
    from syne_tune.experiments.experiment_result import ExperimentResult

    i, e = np.where((np.arange(val.shape[1])[None, :] < ends[:, None]) & np.isfinite(val))
    reports = pd.DataFrame({"i": i, "epoch": e + 1, "metric": val[i, e]})
    winner = ExperimentResult("archive", reports, {"metric_names": ["metric"],
                              "metric_mode": ["min"]}, None, folder).best_config("metric")
    return int(winner["i"]), int(winner["epoch"])


def hpbandster(val, ends, events, rungs, folder, seed):
    from hpbandster.core.base_iteration import Datum
    from hpbandster.core.result import Result

    data = {}
    for i, step, cost in events:
        key = (0, 0, i)
        if key not in data:
            data[key] = Datum(config={"i": i}, config_info={})
        data[key].results[step] = {"loss": float(val[i, step-1]), "info": {}}
        data[key].time_stamps[step] = {"submitted": 0, "started": 0, "finished": cost}
        data[key].exceptions[step] = None
    winner = Result([data], {"max_budget": rungs[-1], "time_ref": 0}).get_incumbent_id()
    return int(winner[2]), rungs[-1]


def dehb(val, ends, events, rungs, folder, seed):
    from dehb import DEHB

    model = DEHB(dimensions=1, configspace=False, min_fidelity=1, max_fidelity=8, eta=2,
                 n_workers=1, seed=seed, output_path=folder, log_level="ERROR", save_freq="end")
    fidelity = dict(zip(rungs, model.fidelities, strict=True))
    for i, step, cost in events:
        config = np.array([i / len(ends)])
        f = fidelity[step]
        cid = model.config_repository.announce_config(config, f)
        # External fixed history supplies the ask slot; tell performs the native DEHB update.
        model._ask_counter += 1
        model.tell(dict(fidelity=f, config=config, config_id=cid, parent_id=0, bracket_id=-1),
                   dict(fitness=float(val[i, step-1]), cost=cost, info={"i": i, "step": step}))
    config, score = model.get_incumbents()
    # DEHB retains a population view. A same-score replacement can update the
    # returned config without updating inc_info; the native config still wins.
    i, step = round(config[0] * len(ends)), model.inc_info["step"]
    if score != val[i, step-1]:
        raise ValueError("DEHB returned config does not match its score at the incumbent fidelity")
    return i, step


def neps(val, ends, events, rungs, folder, seed):
    from neps.state.trial import Trial
    from neps.status.summary import SummaryWriter

    trials = {}
    for order, (i, step, cost) in enumerate(events, 1):
        tid = f"r{i}e{step}"
        trial = Trial.new(trial_id=tid, config={"i": i, "epoch": step}, location="",
                          previous_trial=None, previous_trial_location=None,
                          time_sampled=float(order), worker_id="replay")
        trial.report = Trial.Report(float(val[i, step-1]), cost, None, {}, None, None, "success", 0.)
        trials[tid] = trial
    writer = SummaryWriter(folder)
    artifacts = writer.collect(trials, final=True)
    artifact = next(a for a in artifacts if a.name.startswith("best_config.") or a.name == "best_config")
    (folder / "native_best.txt").write_text(artifact.content)
    matches = re.findall(r"r(\d+)e(\d+)", artifact.content)
    if not matches:
        raise ValueError("Could not read NePS best-config artifact")
    return tuple(map(int, matches[0]))


def ax(val, ends, events, rungs, folder, seed):
    import pandas as pd
    from ax.api.client import Client
    from ax.api.configs import RangeParameterConfig
    from ax.core.data import Data

    client = Client(random_seed=seed)
    client.configure_experiment(parameters=[RangeParameterConfig(name="i", bounds=(0, len(ends)-1),
                                                                 parameter_type="int")])
    client.configure_optimization(objective="-metric")
    signature = client._experiment.metrics["metric"].signature
    data = []
    for i, step in enumerate(ends):
        if not np.isfinite(val[i, step-1]):
            continue
        index = client.attach_trial({"i": i})
        trial = client._experiment.trials[index]
        data.append(dict(trial_index=index, arm_name=trial.arm.name, metric_name="metric", metric_signature=signature,
                         mean=float(val[i, step-1]), sem=0.))
    client._experiment.attach_data(Data(df=pd.DataFrame(data)))
    for row in data:
        trial = client._experiment.trials[row["trial_index"]]
        if ends[int(trial.arm.parameters["i"])] == rungs[-1]:
            trial.mark_completed()
        else:
            trial.mark_early_stopped()
    params, _, _, _ = client.get_best_parameterization(use_model_predictions=False)
    i = int(params["i"])
    return i, int(ends[i])


def select(library, val, ends, events, rungs, folder, seed):
    logging.getLogger().setLevel(logging.ERROR)
    return globals()[library](val, ends, events, rungs, folder, seed)


if __name__ == "__main__":
    _, method, output, seed = sys.argv
    output = Path(output)
    with np.load(output / "input.npz", allow_pickle=False) as z:
        events = [(int(i), int(step), float(cost)) for i, step, cost in z["events"]]
        result = select(method, z["val"], z["ends"], events, z["rungs"].tolist(), output, int(seed))
    (output / "result.json").write_text(json.dumps(list(map(int, result))) + "\n")
