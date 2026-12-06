"""Fetch one pinned public input, or prepare language splits from local sources."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from language_splits import prepare
from sources import LANGUAGE, MODELS, VISION


def verify(path, size, sha):
    if path.stat().st_size != size:
        raise ValueError(f"Wrong source size: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != sha:
        raise ValueError(f"Wrong source checksum: {path}")


def language(task, root, *, local=None):
    cfg = LANGUAGE[task]
    inputs = {}
    for role, (source, size, sha) in cfg["files"].items():
        if local is None:
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(cfg["id"], source, revision=cfg["revision"], repo_type="dataset"))
        else:
            path = local / (role+Path(source).suffix)
        verify(path, size, sha)
        inputs[role] = path
    prepare(task, inputs, root/task)


def vision(task, root, split_receipt=None):
    from datasets import load_dataset

    cfg = VISION[task]
    dataset = load_dataset(cfg["id"], revision=cfg["revision"])
    output = root/task
    if output.exists():
        raise FileExistsError(output)
    dataset.save_to_disk(output)
    if split_receipt is not None:
        import numpy as np

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pools"))
        from vision import load_raw_dataset

        prepared = load_raw_dataset(task, None, datasets=dataset)
        splits = {role: {"size": len(indices), "indices_sha256": hashlib.sha256(
            np.asarray(indices, dtype="<i8").tobytes()).hexdigest()}
            for role, indices in zip(("train", "val", "test"), prepared[1:6:2], strict=True)}
        split_receipt.parent.mkdir(parents=True, exist_ok=True)
        with split_receipt.open("x") as stream:
            json.dump({"dataset": task, "revision": cfg["revision"], "splits": splits}, stream, indent=2)


def model(name, root):
    from huggingface_hub import snapshot_download

    cfg = MODELS[name]
    directory = root/name.replace("/", "--")/cfg["revision"]
    if "file" in cfg:
        files = [cfg["file"]]
    else:
        files = [record[0] for record in cfg["files"]]
    path = Path(snapshot_download(cfg["id"], revision=cfg["revision"], local_dir=directory,
                                  allow_patterns=[*files, "LICENSE*", "NOTICE*", "README.md"]))
    if "file" in cfg:
        verify(path/cfg["file"], cfg["bytes"], cfg["sha256"])
    else:
        # The immutable revision and upstream LFS download specify exact weights.
        for filename, size, *_ in cfg["files"]:
            if (path/filename).stat().st_size != size:
                raise ValueError(f"Incomplete snapshot: {filename}")
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("vision", "language", "model"))
    parser.add_argument("name")
    parser.add_argument("output", type=Path)
    parser.add_argument("--local", type=Path, help="For language data, a directory of cached source roles.")
    parser.add_argument("--split-receipt", type=Path, help="For vision data, also record the fixed-pool split.")
    args = parser.parse_args()
    registry = {"model": MODELS, "vision": VISION, "language": LANGUAGE}
    if args.name not in registry[args.kind]:
        parser.error(f"Choose from {', '.join(registry[args.kind])}")
    if args.split_receipt is not None and args.kind != "vision":
        parser.error("--split-receipt requires vision data")
    if args.kind == "language":
        language(args.name, args.output, local=args.local)
    else:
        if args.local is not None:
            parser.error("--local is for multiple-choice inputs")
        if args.kind == "vision":
            vision(args.name, args.output, args.split_receipt)
        else:
            model(args.name, args.output)


if __name__ == "__main__":
    main()
