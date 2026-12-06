"""Resumable multiple-choice LoRA training with validation-only selection scores."""

import argparse
from contextlib import nullcontext
import gzip
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / name) for name in ("analysis", "pools")]
import language as pool
from archive_scores import language_scores as validation_scores


class Diverged(RuntimeError):
    pass


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def trainable(model):
    return {key: p for key, p in model.named_parameters() if p.requires_grad}


def save_state(path, model, optim, scheduler, step, contract, max_bytes=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    npr = np.random.get_state()
    state = dict(contract=contract, step=step, adapter=cpu_tree(trainable(model)),
                 optimizer=cpu_tree(optim.state_dict()), scheduler=scheduler.state_dict(),
                 python_rng=random.getstate(), torch_rng=torch.get_rng_state(),
                 numpy_rng=(npr[0], npr[1].tolist(), *npr[2:]),
                 cuda_rng=torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None)
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as f:
        tmp = Path(f.name)
        try:
            if max_bytes is None:
                torch.save(state, f)
            else:
                class BoundedWriter:
                    def write(self, data):
                        if f.tell() + memoryview(data).nbytes > max_bytes:
                            raise OSError(f"checkpoint exceeds tmpfs worker quota ({max_bytes} bytes)")
                        return f.write(data)

                    def flush(self):
                        f.flush()

                torch.save(state, BoundedWriter())
            f.flush()
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def load_state(path, model, optim, scheduler, contract):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["contract"] != contract:
        raise ValueError("resume training contract differs from saved state")
    params = trainable(model)
    if params.keys() != state["adapter"].keys():
        raise ValueError("adapter parameter set changed")
    with torch.no_grad():
        for name, p in params.items():
            v = state["adapter"][name]
            if p.shape != v.shape or p.dtype != v.dtype:
                raise ValueError(f"adapter shape/dtype changed: {name}")
            p.copy_(v)
    optim.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    algo, keys, *rest = state["numpy_rng"]
    np.random.set_state((algo, np.asarray(keys, dtype=np.uint32), *rest))
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    if not 0 <= state["step"] == scheduler.last_epoch <= contract["cap"]:
        raise ValueError("checkpoint step and cosine scheduler disagree")
    return state["step"]


def read_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--task", choices=pool.TASKS, required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--weight-decay", type=float, default=0.)
    p.add_argument("--dropout", type=float, default=0.)
    p.add_argument("--alpha-ratio", type=float, default=2.)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cap", type=int, required=True)
    p.add_argument("--stop", type=int)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--eval-steps", type=int, nargs="*")
    p.add_argument("--eval-test", action="store_true")
    p.add_argument("--archive-test-only", action="store_true")
    p.add_argument("--gzip-predictions", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument("--consume-resume", action="store_true")
    p.add_argument("--save", type=Path)
    p.add_argument("--save-max-bytes", type=int)
    p.add_argument("--save-at", type=int)
    p.add_argument("--halt-file", type=Path)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--train-microbatch-tokens", type=int, default=4096)
    p.add_argument("--eval-microbatch-tokens", type=int, default=8192)
    p.add_argument("--score-microbatch-tokens", type=int, default=2048)
    a = p.parse_args()
    a.stop = a.cap if a.stop is None else a.stop
    a.eval_steps = {a.stop} if a.eval_steps is None else set(a.eval_steps)
    a.save_at = a.stop if a.save_at is None and a.save else a.save_at
    if not (0 < a.stop <= a.cap and 0 < a.lr and a.rank > 0 and 0 <= a.dropout < 1
            and a.weight_decay >= 0 and a.alpha_ratio > 0
            and all(0 <= i <= a.stop for i in a.eval_steps)
            and all(math.isfinite(x) for x in (a.lr, a.dropout, a.weight_decay, a.alpha_ratio))
            and (a.save_at is None or (a.save is not None and 0 <= a.save_at <= a.stop))
            and (not a.archive_test_only or (a.eval_test))
            and (not a.consume_resume or a.resume)
            and (a.save_max_bytes is None or (a.save and a.save_max_bytes > 0))
            and min(a.train_microbatch_tokens, a.eval_microbatch_tokens,
                    a.score_microbatch_tokens, a.eval_batch_size) > 0):
        p.error("invalid LoRA, step or microbatch settings")
    return a


def emit(f, row):
    f.write(json.dumps(row, allow_nan=False) + "\n")
    f.flush()


def evaluate(pool, model, tokenizer, prepared, args, preds, step, split):
    pool.sync(args.device)
    t0 = perf_counter()
    model.eval()
    with torch.inference_mode():
        options = pool.option_scores(model, prepared, tokenizer.eos_token_id, args)
    pool.sync(args.device)
    elapsed = perf_counter() - t0
    rows = []
    for (row, _), values in zip(prepared, options, strict=True):
        if not all(map(math.isfinite, values)):
            raise Diverged(f"nonfinite {split} score at {step}: {row.id}")
        rows.append(dict(step=step, split=split, id=row.id, gold=row.answer, option_logprobs=values,
                         prediction=max(range(len(values)), key=values.__getitem__)))
    for row in rows:
        preds.write(json.dumps(row, allow_nan=False) + "\n")
    preds.flush()
    return options, rows, elapsed


def execute(a, metadata, predictions, test_archive=None):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM
    a.device = "cuda"
    a.batch_size, a.max_length, a.revision = 8, 960, pool.REVISIONS[a.model]
    root = a.snapshot.resolve()
    a.use_default_bos = a.model == "allenai/OLMo-2-1124-7B"
    contract = {k: getattr(a, k) for k in ("model", "revision", "task", "lr", "rank", "weight_decay",
                "dropout", "alpha_ratio", "seed", "cap", "batch_size", "max_length",
                "train_microbatch_tokens", "score_microbatch_tokens")}
    splits = pool.read_splits(a.splits)
    expected = (1000, 400, 496 if a.task == "openbookqa" else 800)
    if tuple(map(len, splits)) != expected:
        raise ValueError("Frozen split sizes changed.")
    contract["splits"] = str(a.splits.resolve())
    contract["snapshot"] = str(root)
    tokenizer = pool.load_tokenizer(root)
    train, val, test = pool.prepare_bos(tokenizer, pool.prepare(tokenizer, splits, a.max_length), a)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    model = AutoModelForCausalLM.from_pretrained(root, local_files_only=True, trust_remote_code=False,
                                                use_safetensors=True, dtype=torch.bfloat16).to(a.device)
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=a.rank, lora_alpha=a.alpha_ratio*a.rank,
                                            lora_dropout=a.dropout, target_modules="all-linear", bias="none"))
    optim = torch.optim.AdamW(trainable(model).values(), lr=a.lr, weight_decay=a.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=a.cap)
    start = load_state(a.resume, model, optim, scheduler, contract) if a.resume else 0
    if a.consume_resume:
        a.resume.unlink()
    if start > a.stop or (a.save_at is not None and a.save_at < start):
        raise ValueError("stop/save step predates checkpoint")
    sequence = islice(pool.batches(train, a.seed, a.batch_size), start, None)
    last = start
    pool.sync(a.device)
    train_start = perf_counter()
    emit(metadata, dict(event="ready", step=start, **contract, eval_batch_size=a.eval_batch_size,
                        eval_microbatch_tokens=a.eval_microbatch_tokens, test_scored=a.eval_test))
    train_s = 0.
    try:
        for step in range(start, a.stop+1):
            last = step
            if a.halt_file and a.halt_file.exists():
                emit(metadata, dict(status="halted", step=step))
                return False
            if step in a.eval_steps or step == a.save_at or step == a.stop:
                pool.sync(a.device)
                train_s += perf_counter() - train_start
                if step in a.eval_steps:
                    scores, rows, elapsed = evaluate(pool, model, tokenizer, val, a, predictions, step, "val")
                    report = dict(step=step, train_s=train_s, val_eval_s=elapsed,
                                  **validation_scores(scores, [x["gold"] for x in rows]))
                    if a.eval_test:
                        _, held, elapsed = evaluate(pool, model, tokenizer, test, a,
                                                    test_archive or predictions, step, "test")
                        report["test_eval_s"] = elapsed
                        if test_archive is None:
                            report["test_err_pp"] = 100 * sum(x["gold"] != x["prediction"] for x in held)/len(held)
                    report.update(peak_alloc_mib=torch.cuda.max_memory_allocated()/2**20,
                                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                    emit(metadata, report)
                if step == a.save_at:
                    save_state(a.save, model, optim, scheduler, step, contract, a.save_max_bytes)
                    st = a.save.stat()
                    emit(metadata, dict(event="checkpoint", step=step, bytes=st.st_size,
                                        allocated_bytes=st.st_blocks*512))
                train_start = perf_counter()
            if step == a.stop:
                break
            model.train()
            optim.zero_grad(set_to_none=True)
            try:
                pool.backward_update(model, pool.pairs_for_update(next(sequence), tokenizer.eos_token_id),
                                    tokenizer.eos_token_id, a)
            except ValueError as e:
                if str(e) == "nonfinite accumulated training loss":
                    raise Diverged(str(e)) from e
                raise
            optim.step()
            scheduler.step()
    except Diverged as e:
        if a.halt_file:
            a.halt_file.touch()
        emit(metadata, dict(status="diverged", step=last, reason=str(e)))
        return False
    emit(metadata, dict(status="complete", step=last, train_s=train_s))
    return True


def main():
    a = read_args()
    a.output.mkdir(parents=True)
    def predictions_file(name):
        path = a.output / (name + ".jsonl")
        if a.gzip_predictions:
            return gzip.open(path.with_suffix(".jsonl.gz"), "xt", compresslevel=3)
        return path.open("x")

    test = predictions_file("test_predictions") if a.archive_test_only else nullcontext()
    with (a.output / "metrics.jsonl").open("x") as m, predictions_file("predictions") as p, test as t:
        return 0 if execute(a, m, p, t) else 3


if __name__ == "__main__":
    raise SystemExit(main())
