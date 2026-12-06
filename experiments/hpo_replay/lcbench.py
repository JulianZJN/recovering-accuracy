"""Convert the authors' LCBench download to the arrays used for replay."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np


MD5 = "26c8493006358a15ce12041c0bfc12a2"
TAGS = ("Train/val_accuracy", "Train/val_balanced_accuracy", "Train/val_cross_entropy",
        "Train/test_result", "Train/test_balanced_accuracy", "Train/test_cross_entropy", "time")


def author_items(binary):
    # The archive contains Infinity, which the standard decoder preserves.
    stream = io.TextIOWrapper(binary, encoding="utf-8")
    decoder = json.JSONDecoder()
    buffer = ""

    def more():
        nonlocal buffer
        block = stream.read(4 * 1024 * 1024)
        if not block:
            raise EOFError("Incomplete LCBench JSON")
        buffer += block

    def trim():
        nonlocal buffer
        while not (buffer := buffer.lstrip()):
            more()

    def take(char):
        nonlocal buffer
        trim()
        if buffer[0] != char:
            raise ValueError(f"Expected {char!r} in LCBench JSON")
        buffer = buffer[1:]

    def value():
        nonlocal buffer
        trim()
        while True:
            try:
                item, end = decoder.raw_decode(buffer)
                buffer = buffer[end:]
                return item
            except json.JSONDecodeError:
                more()

    take("{")
    trim()
    while buffer[0] != "}":
        name = value()
        take(":")
        yield name, value()
        trim()
        if buffer[0] == "}":
            break
        take(",")
        trim()


def convert(archive, output):
    from benchmark_replay import TASKS_LCBENCH

    digest = hashlib.md5(usedforsecurity=False)
    with archive.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != MD5:
        raise ValueError("Expected the registered LCBench data_2k_lw.zip")
    output.mkdir(parents=True, exist_ok=True)
    ids = [str(i) for i in range(2000)]
    seen = set()
    with zipfile.ZipFile(archive) as z, z.open("data_2k_lw.json") as f:
        for name, records in author_items(f):
            if name not in TASKS_LCBENCH or name in seen or set(records) != set(ids):
                raise ValueError(f"Unexpected LCBench records for {name!r}")
            array = np.empty((2000, 50, 7), dtype=np.float64)
            for i, key in enumerate(ids):
                for j, tag in enumerate(TAGS):
                    values = np.asarray(records[key]["log"][tag], dtype=np.float64)
                    if values.shape != (52,):
                        raise ValueError(f"Unexpected archive length for {name}/{key}/{tag}")
                    array[i, :, j] = values[1:-1] - (values[0] if tag == "time" else 0)
            np.save(output / f"{name}.npy", array, allow_pickle=False)
            seen.add(name)
    if seen != set(TASKS_LCBENCH):
        raise ValueError(f"Missing LCBench tasks: {set(TASKS_LCBENCH)-seen}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    convert(args.archive, args.output)


if __name__ == "__main__":
    main()
