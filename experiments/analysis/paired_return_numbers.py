"""Summarize paired within-archive return gains and differences to fresh searches."""
import argparse
import json
from pathlib import Path

import numpy as np

T975_DF41 = 2.019540948  # Student t quantile, 41 degrees of freedom


def paired(x):
    x = np.asarray(x, dtype=float)
    m = x.mean()
    h = T975_DF41 * x.std(ddof=1) / np.sqrt(len(x))
    return {"mean": float(m), "ci95": [float(m - h), float(m + h)],
            "better_tie_worse": [int((x < -1e-9).sum()), int((np.abs(x) <= 1e-9).sum()), int((x > 1e-9).sum())]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("common_returns", type=Path)
    p.add_argument("reference_searches", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    common_returns = json.loads(args.common_returns.read_text())
    b4 = json.loads(args.reference_searches.read_text())
    rules = ["error_latest", "brier", "ts_nll", "ts_brier"]
    rows = {r: [x for x in common_returns["rows"] if x["selector"] == r] for r in rules}
    key = lambda x: (x["task"], x["proposer"], x["seed"], x["backbone"])
    for r in rules:
        rows[r].sort(key=key)
    base = rows["error_latest"]
    pairs = []
    for i, b in enumerate(base):
        native_raw = b["raw_error_pp"] + b["I0"]
        native_err = b["error_error_pp"] + b["I1"]
        p = {"task": b["task"], "proposer": b["proposer"], "seed": b["seed"], "backbone": b["backbone"],
             "native_raw": native_raw, "native_err": native_err, "G_native": native_raw - native_err}
        for r in rules:
            x = rows[r][i]
            assert key(x) == key(b)
            assert abs((x["raw_error_pp"] + x["I0"]) - native_raw) < 1e-6
            p[r] = {"raw": x["raw_error_pp"], "err": x["error_error_pp"], "I0": x["I0"], "I1": x["I1"],
                    "hist": x["history"]}
        pairs.append(p)

    # Match native Brier-guided searches to pairs: same task/proposer order and the same
    # validation-error re-selection of the raw archive.
    used = set()
    for p in pairs:
        cands = [j for j, r in enumerate(b4["rows"]) if j not in used and r["task"] == p["task"]
                 and r["proposer"] == p["proposer"]
                 and abs(r["raw_archive_reselect_error"] - p["error_latest"]["raw"]) < 1e-6]
        assert cands, p
        used.add(cands[0])
        p["native_brier_search"] = b4["rows"][cands[0]]["native_brier_search"]

    out = {"n_pairs": len(pairs)}
    out["native"] = {"raw_search": float(np.mean([p["native_raw"] for p in pairs])),
                     "error_search": float(np.mean([p["native_err"] for p in pairs])),
                     "brier_search": float(np.mean([p["native_brier_search"] for p in pairs])),
                     "G_native": paired([p["G_native"] for p in pairs])}
    out["rules"] = {}
    for r in rules:
        out["rules"][r] = {
            "raw_archive": float(np.mean([p[r]["raw"] for p in pairs])),
            "error_archive": float(np.mean([p[r]["err"] for p in pairs])),
            "I0": paired([p[r]["I0"] for p in pairs]),
            "I1": paired([p[r]["I1"] for p in pairs]),
            "history": paired([p[r]["hist"] for p in pairs]),
            "reread_minus_error_search": paired([p[r]["raw"] - p["native_err"] for p in pairs]),
            "reread_minus_brier_search": paired([p[r]["raw"] - p["native_brier_search"] for p in pairs]),
        }
    out["ts_brier_minus_ts_nll"] = {
        "raw_archive": paired([p["ts_brier"]["raw"] - p["ts_nll"]["raw"] for p in pairs]),
        "error_archive": paired([p["ts_brier"]["err"] - p["ts_nll"]["err"] for p in pairs]),
    }
    by_task = {}
    for t in sorted({p["task"] for p in pairs}):
        sub = [p for p in pairs if p["task"] == t]
        by_task[t] = {"n": len(sub),
                      "G_native": float(np.mean([p["G_native"] for p in sub])),
                      **{f"I0_{r}": float(np.mean([p[r]["I0"] for p in sub])) for r in rules},
                      **{f"I1_{r}": float(np.mean([p[r]["I1"] for p in sub])) for r in rules},
                      **{f"hist_{r}": float(np.mean([p[r]["hist"] for p in sub])) for r in rules},
                      "tsb_minus_tsn_raw": float(np.mean([p["ts_brier"]["raw"] - p["ts_nll"]["raw"] for p in sub]))}
    out["by_task"] = by_task
    by_tp = {}
    for t, q in sorted({(p["task"], p["proposer"]) for p in pairs}):
        sub = [p for p in pairs if p["task"] == t and p["proposer"] == q]
        by_tp[f"{t}|{q}"] = {"n": len(sub), "G_native": float(np.mean([p["G_native"] for p in sub])),
                             **{f"I0_{r}": float(np.mean([p[r]["I0"] for p in sub])) for r in rules},
                             **{f"I1_{r}": float(np.mean([p[r]["I1"] for p in sub])) for r in rules},
                             **{f"hist_{r}": float(np.mean([p[r]["hist"] for p in sub])) for r in rules}}
    out["by_task_proposer"] = by_tp
    out["pairs"] = pairs
    args.output.write_text(json.dumps(out, indent=1))
    s = out
    print("native", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s["native"].items()})
    for r in rules:
        q = s["rules"][r]
        print(f"{r:13s} raw {q['raw_archive']:.3f} err {q['error_archive']:.3f} I0 {q['I0']['mean']:+.3f} {np.round(q['I0']['ci95'],3)} "
              f"I1 {q['I1']['mean']:+.3f} hist {q['history']['mean']:+.3f} {np.round(q['history']['ci95'],3)} | "
              f"vs err-search {q['reread_minus_error_search']['mean']:+.3f} {np.round(q['reread_minus_error_search']['ci95'],3)} {q['reread_minus_error_search']['better_tie_worse']} | "
              f"vs brier-search {q['reread_minus_brier_search']['mean']:+.3f} {np.round(q['reread_minus_brier_search']['ci95'],3)} {q['reread_minus_brier_search']['better_tie_worse']}")
    print("tsb-tsn", s["ts_brier_minus_ts_nll"])
    for t, v in by_task.items():
        print(t, {k: round(x, 3) for k, x in v.items()})


if __name__ == "__main__":
    main()
