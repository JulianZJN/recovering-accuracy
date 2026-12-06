"""Replay native returns at a fixed budget, resumable per task/monitor/library."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
from importlib.metadata import PackageNotFoundError, version
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time
import traceback

import numpy as np

import benchmark_native as native


SEED = 20261130
ROOT = Path(__file__).resolve().parent
TASKS_LCBENCH = ('APSFailure',
 'Amazon_employee_access',
 'Australian',
 'Fashion-MNIST',
 'KDDCup09_appetency',
 'MiniBooNE',
 'adult',
 'airlines',
 'albert',
 'bank-marketing',
 'blood-transfusion-service-center',
 'car',
 'christine',
 'cnae-9',
 'connect-4',
 'covertype',
 'credit-g',
 'dionis',
 'fabert',
 'helena',
 'higgs',
 'jannis',
 'jasmine',
 'jungle_chess_2pcs_raw_endgame_complete',
 'kc1',
 'kr-vs-kp',
 'mfeat-factors',
 'nomao',
 'numerai28.6',
 'phoneme',
 'segment',
 'shuttle',
 'sylvine',
 'vehicle',
 'volkert')
TASKS_TRANSNAS = ("autoencoder", "class_object", "class_scene", "jigsaw", "normal",
                  "room_layout", "segmentsemantic")


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load(benchmark, task, lcbench_root, transnas_root):
    if benchmark == "lcbench":
        p = lcbench_root / f"{task}.npy"
        arr = np.load(p, mmap_mode="r", allow_pickle=False)
        if arr.shape != (2000, 50, 7):
            raise ValueError(f"Unexpected LCBench shape {arr.shape}")
        return p, np.arange(len(arr)), dict(loss=arr[:, :, 2], error=100 - arr[:, :, 0]), dict(
            loss=arr[:, :, 5], error=100 - arr[:, :, 3]), arr[:, :, 6]
    p = transnas_root / f"{task}.npz"
    with np.load(p, allow_pickle=False) as arr:
        ids = arr["ids"]
        val = {m: arr[f"val_{m}"] for m in ("loss", "error") if f"val_{m}" in arr}
        test = {m: arr[f"test_{m}"] for m in val}
        if len(ids) != 3256 or len(set(ids.tolist())) != len(ids):
            raise ValueError("Invalid TransNAS macro IDs")
        return p, ids, val, test, arr["cumulative_seconds"]


def schedule(val, cost):
    n, cap = val.shape
    if cost.shape != val.shape or not np.isfinite(cost).all() or np.any(cost < 0) or np.any(np.diff(cost) < -1e-7):
        raise ValueError("Invalid archived cumulative time")
    rungs = [(cap + d - 1) // d for d in (8, 4, 2, 1)]
    if len(set(rungs)) != 4:
        raise ValueError("Too few archive epochs for four rungs")
    ends = np.zeros(n, dtype=int)
    active = np.arange(n)
    events, counts, failed_counts = [], [], []
    for depth, ep in enumerate(rungs):
        prior = ends[active]
        increments = cost[active, ep-1] - np.where(prior, cost[active, np.maximum(prior-1, 0)], 0)
        order = np.lexsort((active, increments))
        ends[active] = ep
        valid = np.isfinite(val[active, ep-1])
        counts.append(len(active))
        failed_counts.append(int((~valid).sum()))
        events.extend((int(active[j]), ep, float(increments[j])) for j in order if valid[j])
        if depth < len(rungs)-1:
            good = active[valid]
            best = np.lexsort((good, val[good, ep-1]))
            active = good[best[:n // (2 ** (depth+1))]]
    return ends, events, rungs, counts, failed_counts


def minimum(val, eligible):
    idx = np.flatnonzero(eligible & np.isfinite(val))
    return int(idx[np.argmin(val[idx])]) if idx.size else None


def finite(x):
    return float(x) if np.isfinite(x) else None


def simulate(cell, out, width, lcbench_root, transnas_root, interpreters):
    benchmark, task, monitor, library = cell
    started = time.monotonic()
    row = dict(benchmark=benchmark, task=task, monitor=monitor, library=library, seed=SEED,
               status="failed", checkpoint_kind="archived_epoch_metrics_only")
    try:
        src, ids, val, test, cost = load(benchmark, task, lcbench_root, transnas_root)
        row.update(source=str(src), archive_candidates=len(ids), candidates=min(width or len(ids), len(ids)))
        if monitor not in val:
            row.update(status="unavailable", reason="No matching archive validation/test accuracy metrics")
            return row
        ids, cost = ids[:width], cost[:width]
        val = {k: v[:width] for k, v in val.items()}
        test = {k: v[:width] for k, v in test.items()}
        score = val[monitor]
        n, cap = score.shape
        ends, events, rungs, counts, failed_counts = schedule(score, cost)
        rows = np.arange(n)
        cap_survivor = minimum(score[:, -1], ends == cap)
        exhaustive = minimum(score[:, -1], np.ones(n, dtype=bool))
        history = hashlib.sha256(np.asarray(ends, dtype="<i8").tobytes()).hexdigest()
        row.update(cap=cap, rungs=rungs, rung_attempts=counts, nonfinite_rung_reports=failed_counts,
                   first_rung_candidates=counts[0], cap_attempted=counts[-1],
                   cap_scored=counts[-1] - failed_counts[-1], valid_cap_archive=int(np.isfinite(score[:, -1]).sum()),
                   test_error_cap_available=int(np.isfinite(test["error"][:, -1]).sum()) if "error" in test else 0,
                   test_loss_cap_available=int(np.isfinite(test["loss"][:, -1]).sum()),
                   charged_epochs=int(ends.sum()), full_grid_epochs=n*cap,
                   charged_seconds=float(cost[rows, ends-1].sum()), full_grid_seconds=float(cost[:, -1].sum()),
                   history_ends_sha256=history,
                   cap_survivor=str(ids[cap_survivor]) if cap_survivor is not None else None,
                   exhaustive_cap=str(ids[exhaustive]) if exhaustive is not None else None)
        with TemporaryDirectory(prefix=f"{library}-", dir=out / "tmp") as work:
            work = Path(work)
            python = interpreters.get(library)
            if python:
                np.savez(work / "input.npz", val=score, ends=ends, events=events, rungs=rungs)
                proc = subprocess.run([str(python), str(ROOT / "benchmark_native.py"), library, str(work), str(SEED)],
                                      text=True, capture_output=True, check=False)
                if proc.returncode:
                    raise RuntimeError(proc.stderr or proc.stdout)
                i, step = json.loads((work / "result.json").read_text())
            else:
                i, step = native.select(library, score, ends, events, rungs, work, SEED)
        if not (0 <= i < n and 1 <= step <= ends[i] and np.isfinite(score[i, step-1])):
            raise ValueError(f"Native API returned unobserved or nonfinite state {i}, {step}")
        row.update(status="ok", candidate=str(ids[i]), epoch=int(step),
                   validation=float(score[i, step-1]), at_cap=bool(step == cap),
                   validation_ties_at_returned_value=int(np.sum(
                       (score == score[i, step-1]) & (np.arange(cap)[None, :] < ends[:, None]))))
        for name, values in test.items():
            actual = finite(values[i, step-1])
            ref = finite(values[cap_survivor, -1]) if cap_survivor is not None else None
            oracle = finite(values[exhaustive, -1]) if exhaustive is not None else None
            row[f"test_{name}"] = actual
            row[f"cap_survivor_test_{name}"] = ref
            row[f"exhaustive_cap_test_{name}"] = oracle
            row[f"delta_vs_cap_survivor_test_{name}"] = actual - ref if actual is not None and ref is not None else None
    except Exception as exc:
        row.update(status="failed", reason=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    finally:
        row["wall_seconds"] = round(time.monotonic() - started, 4)
    return row


def summarize(out, cells):
    rows = []
    for cell in cells:
        path = receipt(out, cell)
        rows.append(json.loads(path.read_text()) if path.is_file() else dict(
            zip(("benchmark", "task", "monitor", "library"), cell), status="pending"))
    fields = sorted(set.union(*(set(r)-{"traceback"} for r in rows)))
    with (out / "runs.tmp").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (out / "runs.tmp").replace(out / "runs.csv")
    index = {(r["benchmark"], r["task"], r["monitor"], r["library"]): r for r in rows}
    groups = {}
    crossover = {}
    for bench in sorted({c[0] for c in cells}):
        tasks = sorted({c[1] for c in cells if c[0] == bench})
        libs = sorted({c[3] for c in cells if c[0] == bench})
        for monitor in ("loss", "error"):
            if not all((bench, t, monitor, lib) in index for lib in libs for t in tasks):
                continue
            pairs = {}
            for a, b in combinations(libs, 2):
                pair = [(index[bench, t, monitor, a], index[bench, t, monitor, b]) for t in tasks]
                if any(x["history_ends_sha256"] != y["history_ends_sha256"]
                       for x, y in pair if x["status"] == y["status"] == "ok"):
                    raise ValueError(f"Unmatched histories for {bench}/{monitor}: {a}/{b}")
                pairs[f"{a}/{b}"] = paired(pair)
            levels = {}
            for lib in libs:
                group = [index[bench,t,monitor,lib] for t in tasks]
                levels[lib] = dict(status={k: sum(r["status"] == k for r in group)
                                           for k in ("ok","pending","failed","unavailable")},
                                   deltas={m: stats([r.get(f"delta_vs_cap_survivor_test_{m}") for r in group])
                                           for m in (("error","loss") if bench == "lcbench" else ("error",))})
            complete = []
            for t in tasks:
                group = [index[bench,t,monitor,lib] for lib in libs]
                if all(r["status"] == "ok" for r in group):
                    if len({r["history_ends_sha256"] for r in group}) != 1:
                        raise ValueError("Unmatched histories in common-budget comparison")
                    complete.append(len({(r["candidate"],r["epoch"]) for r in group}))
            groups[f"{bench}/{monitor}"] = dict(planned_tasks=len(tasks), all_libraries_ok=len(complete),
                                                any_library_disagreement_tasks=sum(k > 1 for k in complete),
                                                library=levels, pairs=pairs)
        crossover[bench] = {}
        for lib in libs:
            if all((bench,t,m,lib) in index for t in tasks for m in ("loss","error")):
                crossover[bench][lib] = paired([(index[bench,t,"loss",lib], index[bench,t,"error",lib])
                                                for t in tasks])
    write_json(out / "summary.json", dict(planned=len(rows), status={
        k: sum(r["status"] == k for r in rows) for k in ("ok","pending","failed","unavailable")},
        groups=groups, loss_minus_error_monitor=crossover))


def stats(values):
    values = [v for v in values if v is not None]
    return dict(n=len(values), mean=float(np.mean(values)) if values else None,
                median=float(np.median(values)) if values else None)


def paired(pair):
    scored = [(a,b) for a,b in pair if a["status"] == b["status"] == "ok"]
    changed = sum((a["candidate"],a["epoch"]) != (b["candidate"],b["epoch"]) for a,b in scored)
    return dict(planned=len(pair), paired=len(scored), returned_state_changed=changed,
                returned_candidate_changed=sum(a["candidate"] != b["candidate"] for a,b in scored),
                disagreement_rate=changed/len(scored) if scored else None,
                unavailable=sum("unavailable" in (a["status"],b["status"]) for a,b in pair),
                test_error_delta=stats([a["test_error"] - b["test_error"] for a,b in scored
                                        if a.get("test_error") is not None and b.get("test_error") is not None]))


def receipt(out, cell):
    return out / "cells" / (".".join(cell) + ".json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lcbench-root", type=Path, required=True)
    p.add_argument("--transnas-root", type=Path, required=True)
    p.add_argument("--python", action="append", default=[], metavar="LIBRARY=EXECUTABLE",
                   help="Use a separate environment for an incompatible library.")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--libraries", nargs="+", choices=sorted(native.LIBRARIES))
    a = p.parse_args()
    interpreters = {}
    for pair in a.python:
        key, sep, executable = pair.partition("=")
        if not sep or key not in native.LIBRARIES or key in interpreters or not Path(executable).is_file():
            p.error("--python expects a unique library and an existing executable")
        interpreters[key] = Path(executable).absolute()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "cells").mkdir(exist_ok=True)
    (out / "tmp").mkdir(exist_ok=True)
    tasks = [("lcbench", t) for t in TASKS_LCBENCH]
    if a.smoke:
        tasks = [("lcbench","APSFailure"), ("transnas","class_scene")]
    else:
        tasks.extend(("transnas", t) for t in TASKS_TRANSNAS)
    cells = [(b,t,m,l) for b,t in tasks for m in ("loss","error")
             for l in (a.libraries or native.LIBRARIES)]
    versions = {}
    for l in a.libraries or native.LIBRARIES:
        pypi, api = native.LIBRARIES[l]
        python = interpreters.get(l)
        if python:
            ver = None
            if python.exists():
                check = subprocess.run([str(python), "-c", "import sys; from importlib.metadata import version;"
                                        "print(version(sys.argv[1]))", pypi], text=True, capture_output=True)
                ver = check.stdout.strip() if check.returncode == 0 else None
        else:
            try:
                ver = version(pypi)
            except PackageNotFoundError:
                ver = None
        versions[l] = dict(distribution=pypi, version=ver, native_api=api,
                           python=str(python or Path(os.sys.executable)))
    manifest = dict(smoke=a.smoke, seed=SEED, cpus=a.workers, cells=cells, versions=versions,
                    replay_kind="native return APIs over common externally scheduled archived prefixes; not native proposal/early stopping",
                    common_budget="four synchronous rungs ceil(cap/[8,4,2,1]); half retained; fixed per task/monitor",
                    chronology="rung then incremental archived seconds then candidate ID",
                    test_error="100 - archive accuracy in percentage points; segmentation may use pixel accuracy",
                    full_archive_check="all candidate cap values compared by validation only; reference not charged",
                    checkpoint_kind="archived epoch metrics; no weights in either benchmark",
                    transnas_space="macro", transnas_decoder="pinned SHA-256; torch weights_only=True; NPZ allow_pickle=False",
                    code_sha256={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
                                 for f in ("benchmark_replay.py","benchmark_native.py","transnas.py")})
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        for k in ("cells","versions","code_sha256","seed","smoke"):
            if old[k] != json.loads(json.dumps(manifest[k])):
                raise ValueError(f"Resume must use unchanged {k}; choose a new output directory")
    write_json(manifest_path, manifest)
    queue = []
    for cell in cells:
        path = receipt(out, cell)
        if not path.exists() or a.retry_failed and json.loads(path.read_text())["status"] == "failed":
            queue.append(cell)
    print(f"{len(queue)} queued of {len(cells)} cells", flush=True)
    summarize(out, cells)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        work = {pool.submit(simulate, cell, out, 32 if a.smoke else None, a.lcbench_root, a.transnas_root, interpreters): cell for cell in queue}
        for i, future in enumerate(as_completed(work), 1):
            cell = work[future]
            row = future.result()
            write_json(receipt(out, cell), row)
            print(i, "/".join(cell), row["status"], row.get("reason",""), row["wall_seconds"], flush=True)
            if i % 16 == 0 or i == len(work):
                summarize(out, cells)
    summary = json.loads((out / "summary.json").read_text())
    print(summary["status"], flush=True)
    if summary["status"]["failed"] or (a.smoke and summary["status"]["ok"] != len(cells)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
