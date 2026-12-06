"""Reduce matched winner replay measurements and archive sizes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

def read(path):
    return json.loads(path.read_text())


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def report(directory, output):
    jobs = read(directory / "PLAN.json")
    rows = [read(directory / "cases" / j["cell"] / "result.json") for j in jobs]
    sizes = defaultdict(set)
    for j, r in zip(jobs, rows, strict=True):
        if any(r[k] != v for k, v in j.items()) or r["hardware"] not in r["gpu"]:
            raise ValueError(f"winner or hardware mismatch: {j['cell']}")
        sizes[r["model"], r["config"]["rank"]].add(r["adapter_bytes"])
    if len(rows) != 18 or len(sizes) != 8 or any(len(s) != 1 for s in sizes.values()):
        raise ValueError("missing cases or inconsistent adapter measurements")
    model_sizes = defaultdict(dict)
    for (model, rank), values in sorted(sizes.items()):
        model_sizes[model][rank] = next(iter(values))
    for r in rows:
        r["all_64_adapters_bytes"] = sum(model_sizes[r["model"]][int(rank)] * n
                                         for rank, n in r["archive_rungs_by_rank"].items())
        r["prob_plain_bytes"] = sum(s["plain_jsonl_bytes"] for s in r["archive_storage"].values())
        r["prob_gzip_bytes"] = sum(s["gzip_bytes"] for s in r["archive_storage"].values())
    avg = {k: mean(r[k] for r in rows) for k in (
        "original_test_error_pp", "replay_test_error_pp", "delta_test_error_pp", "test_argmax_agreement",
        "delta_val_cal_brier", "train_s", "val_eval_s", "test_eval_s", "wall_s",
        "prob_plain_bytes", "prob_gzip_bytes", "all_64_adapters_bytes")}
    delta_max = max(abs(r["delta_test_error_pp"]) for r in rows)
    write(output, dict(results=rows, adapter_sizes_bytes=model_sizes,
                                     mean=avg, max_abs_delta_test_error_pp=delta_max))



if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("measurements", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report(args.measurements, args.output)
