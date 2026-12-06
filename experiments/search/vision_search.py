"""Run one cell of the calibrated vision search grid."""

import argparse
import csv
from importlib.metadata import version
import itertools
import json
import math
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from archive_scores import vision_scores as validation_scores

TASKS = ("dermamnist", "dtd", "eurosat")
BACKBONES = ("dinov3_vit_b", "siglip2_b")
PROPOSERS = ("smac_rf", "random_sh", "optuna_tpe")
MONITORS = ("raw_NLL", "val_error", "raw_Brier", "cal_NLL", "cal_Brier")


def cells():
    for i, key in enumerate(itertools.product(TASKS, BACKBONES, range(3), PROPOSERS, MONITORS)):
        task, backbone, seed, proposer, monitor = key
        yield dict(index=i, dataset=task, backbone=backbone, seed=seed, training_seed=seed,
                   proposer=proposer, monitor=monitor)


def archived_validation(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as f:
        return validation_scores(f["val_logits"], f["val_labels"])


def pick_rules(rows):
    return {rule: min(rows, key=lambda r: (
        r["val_wrong"] if rule == "val_error" else r[rule],
        r["config_id"] if rule == "raw_Brier" else -r["ceil_epoch"],
        r["ceil_epoch"] if rule == "raw_Brier" else r["config_id"],
    ))["checkpoint"] for rule in MONITORS}


def build_search_classes(native_search, vision_model):
    import numpy as np
    import torch

    class RungVision(vision_model.Vision):
        @torch.inference_mode()
        def forward_scores(self, model, loader):
            model.eval()
            zz, yy = [], []
            for x, y in loader:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zz.append(model(x.cuda(non_blocking=True)).float().cpu())
                yy.append(y)
            return torch.cat(zz), torch.cat(yy)

        def score(self, model, loader):
            finish_train = perf_counter()
            val_z, val_y = self.forward_scores(model, loader)
            stop_val = perf_counter()
            metrics = validation_scores(val_z.numpy(), val_y.numpy())
            probs = val_z.softmax(1)
            conf, pred = probs.max(1)
            correct = pred.eq(val_y)
            bins = (conf * 15).long().clamp(max=14)
            metrics["ECE"] = float(sum(abs((conf[bins == i] - correct[bins == i].float()).sum())
                                       for i in range(15)) / len(val_y))
            begin_test = perf_counter()
            test_z, test_y = self.forward_scores(model, self.loader(self.test_part, loader.dataset.transform))
            self.payload = dict(val_logits=val_z.numpy(), val_labels=val_y.numpy(),
                                test_logits=test_z.numpy(), test_labels=test_y.numpy())
            self.timing = dict(train_seconds=finish_train-self.rung_start,
                               val_seconds=stop_val-finish_train,
                               test_seconds=perf_counter()-begin_test)
            return metrics

    class Worker(native_search.Search):
        def __init__(self, *args, scratch, **kwargs):
            super().__init__(*args, **kwargs)
            self.scratch = scratch
            self.logits = self.out / "logits"
            self.logits.mkdir()
            self.live = {}
            self.max_scratch = 0
            self.last_optuna = None
            self.budget_stop = None

        def log(self, row):
            if row["status"] == "budget_stop":
                self.budget_stop = row
            super().log(row)

        def prune_storage(self, active, native):
            saved = set(pick_rules(self.history).values()) if self.history else set()
            saved.update(self.live[k]["checkpoint"] for k in active | native if k in self.live)
            for p in self.scratch.glob("*.pt"):
                if p.name.endswith("-opt.pt"):
                    keep = p.name.removesuffix("-opt.pt") in active
                else:
                    keep = p.name in saved
                if not keep:
                    p.unlink()

        def scratch_bytes(self):
            used = sum(p.stat().st_blocks * 512 for p in self.scratch.glob("*.pt"))
            self.max_scratch = max(self.max_scratch, used)
            return used

        def rung(self, config, budget, **native):
            key = native_search.config_id(config)
            if self.cell["proposer"] == "optuna_tpe":
                key = f"{key}-{native['native_trial']}"
                if key != self.last_optuna:
                    capped = [r for r in self.history if r["requested_budget"] == self.cap]
                    best = min(capped, key=lambda r: (r[self.monitor], r["native_trial"]), default=None)
                    self.prune_storage({key}, {best["config_id"]} if best else set())
                    self.last_optuna = key
            prior = self.live.get(key)
            start = prior["ceil_epoch"] if prior else 0
            epoch = math.ceil(budget)
            delta = epoch - start
            if delta < 0:
                raise ValueError(f"non-monotone fidelity {start} -> {epoch}")
            info = dict(config_id=key, config=json.dumps(config, sort_keys=True), requested_budget=budget,
                        ceil_epoch=epoch, previous_epoch=start, **native)
            if self.used + delta > self.limit:
                self.stop = "next_native_rung_exceeds_epoch_cap"
                self.log(dict(info, status="budget_stop", trained_epochs=0,
                              cumulative_trained_epochs=self.used))
                return None
            begin, wall_start = perf_counter(), time()
            path = f"{key}-e{epoch}.pt"
            if delta:
                # A r32 adapter + both Adam moments is below 128 MiB for either backbone.
                if self.scratch_bytes() + 128*2**20 > self.args.scratch_limit:
                    raise RuntimeError("worker scratch quota exhausted")
                self.model.rung_start = begin
                try:
                    metrics = self.model.rung(config, epoch, self.cap, self.scratch / path,
                                              self.scratch / prior["checkpoint"] if prior else None,
                                              self.scratch / f"{key}-opt.pt")
                    np.savez_compressed(self.logits / path.replace(".pt", ".npz"), **self.model.payload)
                except Exception as exc:
                    self.log(dict(info, status="failed", trained_epochs=0,
                                  cumulative_trained_epochs=self.used, seconds=perf_counter()-begin,
                                  error=repr(exc)))
                    raise
                self.model.payload = None
                timing = self.model.timing
                self.scratch_bytes()
            else:
                path = prior["checkpoint"]
                metrics = {k: prior[k] for k in (*MONITORS, "val_wrong", "ECE")}
                timing = dict(train_seconds=0., val_seconds=0., test_seconds=0.)
            if not all(math.isfinite(v) for v in metrics.values()):
                raise RuntimeError("non-finite validation metrics")
            self.used += delta
            row = dict(info, status="ok", trained_epochs=delta, cumulative_trained_epochs=self.used,
                       seconds=perf_counter()-begin, checkpoint=path,
                       started_at=wall_start, ended_at=time(), **timing, **metrics)
            self.history.append(row)
            self.live[key] = row
            self.log(row)
            return row[self.monitor]

        def smac(self):
            scenario = native_search.Scenario(self.cs, output_directory=self.out / "smac", seed=self.cell["seed"],
                                    deterministic=True, min_budget=2, max_budget=self.cap, n_workers=1,
                                    n_trials=10000)
            selector = (native_search.RandomSelector(scenario) if self.cell["proposer"] == "random_sh"
                        else native_search.MultiFidelityFacade.get_config_selector(scenario))
            design = native_search.MultiFidelityFacade.get_initial_design(
                scenario, n_configs=0,
                additional_configs=[native_search.Configuration(self.cs, v) for v in self.initial])
            hb = native_search.MultiFidelityFacade.get_intensifier(scenario, eta=2)
            facade = native_search.MultiFidelityFacade(scenario, None, config_selector=selector,
                                             initial_design=design, intensifier=hb)
            key = lambda c: native_search.config_id(native_search.config_dict(c))
            for trial in range(scenario.n_trials):
                if self.used == self.limit:
                    break
                info = facade.ask()
                active = {key(c) for groups in hb._tracker.values() for _, configs in groups for c in configs}
                self.prune_storage(active, {key(c) for c in hb.get_incumbents()})
                score = self.rung(
                    native_search.config_dict(info.config), float(info.budget), origin=info.config.origin,
                    native_trial=trial, native_seed=info.seed,
                    surrogate_budgets=(json.dumps(selector._considered_budgets)
                                       if self.cell["proposer"] == "smac_rf" else ""),
                )
                if score is None:
                    break
                facade.tell(info, native_search.TrialValue(cost=score, time=self.history[-1]["seconds"]))
            incumbent = hb.get_incumbent()
            if incumbent is None:
                raise RuntimeError("SMAC returned no incumbent")
            self.stop = self.stop or ("spent_epoch_cap" if self.used == self.limit else "native_trial_limit")
            return max((r for r in self.history if r["config_id"] == key(incumbent)),
                       key=lambda r: r["requested_budget"])

        def finish(self, native, replay_directory):
            logged = []
            with Path(self.stream.name).open(newline="") as fs:
                for r in csv.DictReader(fs):
                    if r["status"] != "ok":
                        continue
                    for k in (*MONITORS, "requested_budget", "seconds"):
                        r[k] = float(r[k])
                    for k in ("native_trial", "ceil_epoch", "val_wrong",
                              "cumulative_trained_epochs", "trained_epochs"):
                        r[k] = int(r[k])
                    logged.append(r)
            if len(logged) != len(self.history):
                raise ValueError("missing rows in runs.csv")
            recomputed = []
            worst = {k: 0. for k in MONITORS}
            mismatches = 0
            scores = {}
            for r in logged:
                state = r["checkpoint"]
                if state not in scores:
                    scores[state] = archived_validation(self.logits / state.replace(".pt", ".npz"))
                metrics = scores[state]
                for k in worst:
                    worst[k] = max(worst[k], abs(r[k] - metrics[k]))
                mismatches += r["val_wrong"] != metrics["val_wrong"]
                recomputed.append(dict(r, **metrics))
            original, rerun = pick_rules(logged), pick_rules(recomputed)
            if mismatches or any(v >= 1e-6 for v in worst.values()) or original != rerun:
                raise ValueError(f"float32 archive check failed: {worst} {mismatches} {original} {rerun}")
            replay_directory.mkdir()
            replay = Replay(self.cell, self.args, replay_directory, None, None,
                            rows=recomputed, budget_stop=self.budget_stop)
            repeated = native_search.Search.optuna(replay) if self.cell["proposer"] == "optuna_tpe" else native_search.Search.smac(replay)
            if repeated["checkpoint"] != native["checkpoint"] or len(replay.history) != len(logged):
                raise ValueError("native action changed when replaying float32 validation")
            picks = dict(native=native["checkpoint"], **original)
            self.out.joinpath("weights").mkdir()
            test_errors = {}
            for state in sorted(set(picks.values())):
                shutil.copy2(self.scratch / state, self.out / "weights" / state)
                with np.load(self.logits / state.replace(".pt", ".npz"), allow_pickle=False) as cache:
                    z, y = cache["test_logits"], cache["test_labels"]
                if z.dtype != np.float32 or not np.isfinite(z).all():
                    raise ValueError(f"invalid held-out archive: {state}")
                test_errors[state] = float(100*np.mean(z.argmax(1) != y))
            return dict(status="complete", cell=self.cell, actual_epochs=self.used, rungs=len(logged),
                        cap_survivors=sum(r["requested_budget"] == self.cap for r in logged),
                        stop_reason=self.stop, picks=picks, unique_weights=len(set(picks.values())),
                        heldout_error_pp={k: test_errors[state] for k, state in picks.items()},
                        max_validation_deltas=worst, error_count_mismatches=mismatches,
                        native_replay_matches=True, archive_reselection_matches=True,
                        max_scratch_bytes=self.max_scratch)

    class Replay(native_search.Search):
        def __init__(self, *args, rows, budget_stop, **kwargs):
            super().__init__(*args, **kwargs)
            self.rows, self.budget_stop = iter(rows), budget_stop

        def rung(self, config, budget, **native):
            key = native_search.config_id(config)
            if self.cell["proposer"] == "optuna_tpe":
                key = f"{key}-{native['native_trial']}"
            row = next(self.rows, None)
            if row is None:
                stop = self.budget_stop
                if stop and (key, budget) == (stop["config_id"], stop["requested_budget"]):
                    self.stop = "next_native_rung_exceeds_epoch_cap"
                    return None
                raise ValueError("replay requested a rung outside the saved history")
            if (key, budget, native["native_trial"]) != (
                row["config_id"], row["requested_budget"], row["native_trial"]
            ):
                raise ValueError(f"recomputed validation changed scheduling at trial {native['native_trial']}")
            self.history.append(row)
            self.used = row["cumulative_trained_epochs"]
            return row[self.monitor]

    return RungVision, Worker


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--backbone", choices=BACKBONES, required=True)
    p.add_argument("--seed", type=int, choices=range(3), required=True)
    p.add_argument("--proposer", choices=PROPOSERS, required=True)
    p.add_argument("--monitor", choices=MONITORS, required=True)
    p.add_argument("--data", type=Path, required=True, help="DatasetDict saved to disk")
    p.add_argument("--weights", type=Path, required=True, help="Pinned safetensors")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scratch", type=Path, help="Temporary checkpoint parent (defaults to output directory)")
    p.add_argument("--scratch-limit-gib", type=float, default=5)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--legacy", action="store_true", help="Use the original uncalibrated-search archive protocol")
    p.add_argument("--smoke-rungs", type=int, default=0, help="Train this many real rungs, with the full cosine horizon")
    a = p.parse_args()
    import vision_native as native
    import vision_model as base

    if version("smac") != "2.4.1" or version("ConfigSpace") != "1.2.2":
        p.error("This experiment uses SMAC 2.4.1 and ConfigSpace 1.2.2.")
    if a.proposer == "optuna_tpe" and version("optuna") != "4.6.0":
        p.error("This experiment uses Optuna 4.6.0.")
    if a.smoke_rungs < 0 or a.scratch_limit_gib <= 0 or a.workers < 0:
        p.error("Invalid smoke, scratch or worker setting.")
    if a.legacy and (a.smoke_rungs or a.monitor == "cal_NLL" or a.monitor == "cal_Brier"):
        p.error("Legacy mode is for full-budget, uncalibrated original searches.")
    if a.legacy and a.proposer == "optuna_tpe" and a.task != "dtd":
        p.error("Legacy Optuna cells were run on DTD only.")
    cell, = [s for s in cells() if (s["dataset"], s["backbone"], s["seed"], s["proposer"], s["monitor"])
             == (a.task, a.backbone, a.seed, a.proposer, a.monitor)]
    if a.legacy and a.monitor == "raw_Brier":
        cell["monitor"] = "Brier"
    assets = {"datasets": {a.task: {"disk": str(a.data.resolve())}},
              "weights": {a.backbone: str(a.weights.resolve())}}
    a.pilot = False
    a.scratch_limit = int(a.scratch_limit_gib * 2**30)
    a.out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    model_type, search_type = build_search_classes(native, base)

    class SmokeComplete(Exception):
        pass

    class SmokeSearch(search_type):
        def rung(self, config, budget, **kwargs):
            if len(self.history) >= a.smoke_rungs:
                raise SmokeComplete
            return super().rung(config, budget, **kwargs)

    fields = native.FIELDS if a.legacy else (
        *[k for k in native.FIELDS if k != "Brier"], "raw_Brier", "cal_NLL", "cal_Brier",
        "val_wrong", "train_seconds", "val_seconds", "test_seconds", "started_at", "ended_at")
    scratch_parent = a.scratch or a.out
    with TemporaryDirectory(prefix="search-", dir=scratch_parent) as folder, (a.out/"runs.csv").open("x", newline="") as stream:
        scratch = Path(folder)
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        if a.legacy:
            (a.out/"weights").mkdir()
            search = native.Search(cell, a, a.out, writer, stream)
            model = base.Vision(cell, assets, a.out, pilot=False, batch=32, workers=a.workers)
        else:
            search = (SmokeSearch if a.smoke_rungs else search_type)(cell, a, a.out, writer, stream, scratch=scratch)
            model = model_type(cell, assets, a.out, pilot=False, batch=32, workers=a.workers)
        search.model = model
        test = model.splits["test"]
        model.test_part = test, base.stratified(model.labels(test), base.CAPS[a.task][2], 20261131)
        native.write_json(a.out/"manifest.json", dict(
            cell=cell, splits=model.data_receipt, final_split=model.split_receipt(*model.test_part),
            initial_design=search.initial, batch=32, workers=a.workers))
        try:
            incumbent = search.optuna() if a.proposer == "optuna_tpe" else search.smac()
        except SmokeComplete:
            result = dict(status="smoke_complete", cell=cell, rungs=len(search.history), actual_epochs=search.used)
        else:
            result = (search.summarize(incumbent) if a.legacy
                      else search.finish(incumbent, scratch/"native_replay"))
    result["wall_seconds"] = perf_counter()-start
    native.write_json(a.out/"summary.json", result)


if __name__ == "__main__":
    main()
