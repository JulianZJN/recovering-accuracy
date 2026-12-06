"""Reduce recorded temperature reversals and label-smoothing outcomes."""

import argparse
import gzip
import json
from pathlib import Path


def read(path):
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "rt") as stream:
        return json.load(stream)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("vision", "language", "smoothing_certificates", "smoothing_results", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    vision, language, cert, results = map(read, (args.vision, args.language,
                                                     args.smoothing_certificates, args.smoothing_results))
    categories = {
        "vision_summary": vision["certificate_summary"],
        "vision_by_task": vision["certificate_by_task"],
        "llm_summary": language["certificate_summary"],
        "llm_by_task": language["certificate_by_task"],
        "ls_summary": cert["arm_summary"],
        "ls_by_task": cert["task_summary"],
    }
    rules = ("raw_nll", "xfit_ts_nll", "brier", "error_then_latest", "hf_smoothed_ce")
    table = {task: {m: dict(ce_own_cap_pp=float(values["methods"][m].get("baseline_own_cap_penalty_pp", 0)),
                          ls_own_cap_pp=float(values["methods"][m]["ls_own_cap_penalty_pp"])) for m in rules}
             for task, values in results["tasks"].items()}
    args.output.write_text(json.dumps(dict(certificates_full=categories, ls_full_methods_table=table),
                                      indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
