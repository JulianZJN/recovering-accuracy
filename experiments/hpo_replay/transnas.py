"""Decode the previously pinned TransNAS archive without general pickle loading."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


PIN = "1974b0ba21872494fabb541616e9bdae740242eecd6df5c5893747291364bc10"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    src = args.archive
    with src.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == PIN
    print(f"{torch.__version__}, CPU weights_only=True, SHA256={PIN}", flush=True)
    db = torch.load(src, map_location="cpu", weights_only=True)
    macro = db["data"]["macro"]
    ids = sorted(macro)
    assert len(ids) == 3256
    root = args.output
    root.mkdir(exist_ok=True)
    meta = {}
    for task in sorted(macro[ids[0]]):
        records = [macro[i][task] for i in ids]
        metrics = set.intersection(*(set(r["metrics"]) for r in records))
        cap, = {r["total_epochs"] for r in records}
        print(task, cap, sorted(metrics), flush=True)
        fields = {"cumulative_seconds": "time_elapsed"}
        suffix = "l1_loss" if task in ("normal", "autoencoder") else "loss"
        fields.update(val_loss=f"valid_{suffix}", test_loss=f"test_{suffix}")
        if {"valid_top1", "test_top1"} <= metrics:
            fields.update(val_error="valid_top1", test_error="test_top1")
        if task == "segmentsemantic":
            fields.update(val_error="valid_acc", test_error="test_acc")
        arrays = {}
        for key, field in fields.items():
            x = np.asarray([r["metrics"][field] for r in records], dtype=float)
            assert x.shape == (len(ids), cap)
            if key.endswith("_error"):
                finite = x[np.isfinite(x)]
                assert finite.min() >= 0 and finite.max() <= 100
                multiplier = 100 if finite.max() <= 1 else 1
                print(f"{task}: {field} range [{finite.min()}, {finite.max()}], scale={multiplier}", flush=True)
                x = 100 - multiplier*x
            arrays[key] = x
        cost = arrays["cumulative_seconds"]
        assert np.all(np.isfinite(cost)) and np.all(cost >= 0) and np.all(np.diff(cost, axis=1) >= 0)
        tmp = root / f"{task}.tmp"
        with tmp.open("wb") as f:
            np.savez(f, ids=np.asarray(ids, dtype=str), **arrays)
        tmp.replace(root / f"{task}.npz")
        meta[task] = dict(shape=[len(ids), cap], source_fields=fields, available_fields=sorted(metrics),
                          nonfinite={k: int((~np.isfinite(v)).sum()) for k,v in arrays.items()})
    (root / "export_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
