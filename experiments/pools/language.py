"""Train one LoRA classifier in the multiple-choice candidate pool."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
import string
import sys
import time
import unicodedata

TASKS = ("arc_challenge", "boolq", "financial_phrasebank", "medqa", "openbookqa", "sciq")
REVISIONS = {'HuggingFaceTB/SmolLM3-3B': 'a07cc9a04f16550a088caea529712d1d335b0ac1',
 'microsoft/Phi-4-mini-instruct': 'cfbefacb99257ffa30c83adab238a50856ac3083',
 'Qwen/Qwen3-4B': '1cfa9a7208912126459214e8b04321603b3df60c',
 'allenai/OLMo-2-1124-7B': '7df9a82518afdecae4e8c026b27adccc8c1f0032'}


@dataclass(frozen=True)
class Example:
    id: str
    group: str
    question: str
    choices: tuple
    answer: int


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def read_splits(root):
    groups, ids, prompts = set(), set(), set()
    splits = []
    for split in ("train", "val", "test"):
        rows = []
        split_groups = set()
        with (root / f"{split}.jsonl").open() as f:
            for line in f:
                e = json.loads(line)
                x = Example(e["id"], e["group"], e["question"], tuple(e["choices"]), e["answer"])
                if (not all(isinstance(s, str) and s.strip() for s in (x.id, x.group, x.question, *x.choices))
                        or x.id in ids or x.group in groups or normalized(x.question) in prompts):
                    raise ValueError(f"{split}: empty, repeated or leaking ID/group/question: {x.id}")
                if not (2 <= len(x.choices) <= 5 and len(set(map(normalized, x.choices))) == len(x.choices)
                          and type(x.answer) is int and 0 <= x.answer < len(x.choices)):
                    raise ValueError(f"{split}: invalid multiple-choice label: {x.id}")
                rows.append(x)
                ids.add(x.id)
                split_groups.add(x.group)
                prompts.add(normalized(x.question))
        if not rows:
            raise ValueError(f"{split}: empty split")
        groups.update(split_groups)
        splits.append(rows)
    return splits


def prompt(example):
    options = "".join(f"\n{a}. {v}" for a, v in zip(string.ascii_uppercase, example.choices))
    instruction = "Answer with the letter only."
    return f"{instruction}\n\n{example.question}{options}\nAnswer:"


def pack(tokenizer, row, limit):
    prefix = tokenizer.encode(prompt(row), add_special_tokens=False)
    values = string.ascii_uppercase[:len(row.choices)]
    continuations = [tokenizer.encode(" " + v, add_special_tokens=False) for v in values]
    # Use exactly the same token boundary for training, NLL and option scoring.
    if not prefix or any(not x for x in continuations) or len({tuple(x) for x in continuations}) != len(continuations):
        raise ValueError(f"{row.id}: empty prompt or invalid option tokenization")
    if len(prefix) + max(map(len, continuations)) > limit:
        raise ValueError(f"{row.id}: exceeds max length {limit}; no silent truncation")
    return prefix, continuations


def pick(row):
    return row.answer


def batches(rows, seed, batch_size):
    rng = random.Random(seed)
    pool = list(rows)
    while True:
        rng.shuffle(pool)
        for i in range(0, len(pool), batch_size):
            yield pool[i:i+batch_size]


def prepare(tokenizer, splits, max_length):
    return [[(row, pack(tokenizer, row, max_length)) for row in split] for split in splits]


def adapter(model, args):
    from peft import LoraConfig, get_peft_model
    return get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=args.rank, lora_alpha=2*args.rank,
                                            lora_dropout=0., target_modules="all-linear", bias="none"))


def milestones(updates, every=32):
    if updates < 1 or every < 1:
        raise ValueError("updates and milestone interval must be positive")
    return (*range(0, updates, every), updates)


def prepare_bos(tokenizer, prepared, args):
    if not args.use_default_bos:
        return prepared
    bos = tokenizer.bos_token_id
    if bos is None:
        raise ValueError("pinned OLMo tokenizer has no BOS token")
    out = []
    for split in prepared:
        selected = []
        for row, (prefix, options) in split:
            reserve = max(map(len, options))
            if prefix[0] == bos or 1 + len(prefix) + reserve > args.max_length:
                raise ValueError(f"{row.id}: duplicated BOS or BOS exceeds max-length")
            selected.append((row, ([bos] + prefix, options)))
        out.append(selected)
    return out


def microbatches(widths, budget, rows, *, suffixes=None, score_budget=None):
    """Stable length sorting, then pack against padded tensor dimensions."""
    suffixes = [0] * len(widths) if suffixes is None else suffixes
    order = sorted(range(len(widths)), key=lambda i: widths[i])
    pending, largest_suffix = [], 0
    for i in order:
        w, s = widths[i], suffixes[i]
        if w > budget or (score_budget is not None and s > score_budget):
            raise ValueError(f"row {i} needs width {w}, score width {s}; budgets {budget}, {score_budget}")
        n = len(pending) + 1
        if n > rows or n * w > budget or (score_budget is not None and n * max(largest_suffix, s) > score_budget):
            yield pending
            pending, largest_suffix = [], 0
        pending.append(i)
        largest_suffix = max(largest_suffix, s)
    if pending:
        yield pending


def left_pad(seqs, eos, device):
    import torch

    width = max(map(len, seqs))
    gaps = [width - len(seq) for seq in seqs]
    ids = torch.tensor([[eos] * gap + seq for gap, seq in zip(gaps, seqs)], dtype=torch.long, device=device)
    mask = torch.tensor([[0] * gap + [1] * len(seq) for gap, seq in zip(gaps, seqs)],
                        dtype=torch.long, device=device)
    return ids, mask


def forward_tail(model, seqs, eos, device, keep):
    ids, mask = left_pad(seqs, eos, device)
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    logits = model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False,
                   logits_to_keep=keep).logits
    if logits.ndim != 3 or logits.shape[:2] != (len(seqs), keep):
        raise ValueError("model did not honor logits_to_keep")
    return logits


def token_nll(model, pairs, eos, device):
    import torch
    import torch.nn.functional as F

    keep = max(len(suffix) for _, suffix in pairs)
    seqs = [prefix + suffix[:-1] for prefix, suffix in pairs]
    logits = forward_tail(model, seqs, eos, device, keep)
    labels = torch.tensor([[-100] * (keep - len(suffix)) + suffix for _, suffix in pairs],
                          dtype=torch.long, device=device)
    return F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(),
                           ignore_index=-100, reduction="none").view_as(labels)


def pairs_for_update(rows, eos):
    return [(p, options[pick(row)] + ([] if row.choices else [eos])) for row, (p, options) in rows]


def score_batches(pairs, args, *, training=False):
    budget = args.train_microbatch_tokens if training else args.eval_microbatch_tokens
    cap = len(pairs) if training else args.eval_batch_size
    return microbatches([len(p) + len(y) - 1 for p, y in pairs], budget, cap,
                        suffixes=[len(y) for _, y in pairs], score_budget=args.score_microbatch_tokens)


def backward_update(model, pairs, eos, args, *, collect=False):
    import torch

    # All microbatches share the original optimizer batch's target-token denominator.
    denominator = sum(len(suffix) for _, suffix in pairs)
    nll = []
    for indices in score_batches(pairs, args, training=True):
        count = token_nll(model, [pairs[i] for i in indices], eos, args.device).sum()
        loss = count / denominator
        nll.append(count.detach())
        loss.backward()
    total = torch.stack(nll).sum()
    if not bool(torch.isfinite(total)):
        raise ValueError("nonfinite accumulated training loss")
    return float(total) / denominator if collect else None


def score_sums(model, pairs, eos, args):
    scores = [None] * len(pairs)
    for indices in score_batches(pairs, args):
        nll = token_nll(model, [pairs[i] for i in indices], eos, args.device)
        for i, values in zip(indices, nll.cpu().tolist(), strict=True):
            scores[i] = sum(values)
    return scores


def option_scores(model, data, eos, args):
    import torch

    scores = [[None] * len(opts) for _, (_, opts) in data]
    one = [i for i, (_, (_, opts)) in enumerate(data) if all(len(o) == 1 for o in opts)]
    for batch in microbatches([len(data[i][1][0]) for i in one], args.eval_microbatch_tokens,
                              min(args.eval_batch_size, args.score_microbatch_tokens)):
        indices = [one[j] for j in batch]
        packed = [data[i][1] for i in indices]
        logits = forward_tail(model, [p for p, _ in packed], eos, args.device, 1)
        lp = logits[:, 0].float().log_softmax(-1)
        width = max(len(options) for _, options in packed)
        ids = torch.tensor([[o[0] for o in options] + [0] * (width - len(options)) for _, options in packed],
                           dtype=torch.long, device=args.device)
        for i, vals, (_, options) in zip(indices, lp.gather(-1, ids).cpu().tolist(), packed, strict=True):
            scores[i] = vals[:len(options)]
    loc, pairs = [], []
    for i, (_, (prefix, options)) in enumerate(data):
        if scores[i][0] is None:
            for j, suffix in enumerate(options):
                loc.append((i, j))
                pairs.append((prefix, suffix))
    for (i, j), nll in zip(loc, score_sums(model, pairs, eos, args), strict=True):
        scores[i][j] = -nll
    return scores


def evaluate_mc(model, tokenizer, data, args, step, split, output):
    import torch

    nll, count, hits = 0., 0, 0
    model.eval()
    with torch.inference_mode():
        options = option_scores(model, data, tokenizer.eos_token_id, args)
    for (row, (_, suffixes)), scores in zip(data, options, strict=True):
        prediction = max(range(len(scores)), key=scores.__getitem__)
        correct = prediction == row.answer
        nll -= scores[row.answer]
        count += len(suffixes[row.answer])
        hits += correct
        write_prediction(output, step, split, row, prediction, correct, scores)
    result = dict(accuracy=hits / len(data), examples=len(data))
    if split == "val":
        result.update(token_nll=nll / count, tokens=count)
    return result


def write_prediction(output, step, split, row, prediction, correct, scores=None):
    if output is not None:
        output.write(json.dumps(dict(step=step, split=split, id=row.id, prediction=prediction, gold=row.answer,
                                     correct=correct, option_logprobs=scores), allow_nan=False) + "\n")


def optimizer_and_schedule(model, args):
    import torch

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=0.)
    schedule = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.updates)
                if args.lr_schedule == "cosine" else None)
    return optimizer, schedule


def sync(device):
    import torch

    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def fit(model, tokenizer, prepared, args, metrics, predictions, evaluate=evaluate_mc):
    optimizer, schedule = optimizer_and_schedule(model, args)
    train, val, test = prepared
    at = set(milestones(args.updates, args.milestone_every))
    sequence = batches(train, args.seed, args.batch_size)
    eos = tokenizer.eos_token_id
    tick = time.perf_counter()
    for step in range(args.updates + 1):
        if step in at:
            sync(args.device)
            begin = time.perf_counter()
            train_elapsed = begin - tick
            times, ev = {}, {}
            for split, data in (("val", val), ("test", test)):
                before = time.perf_counter()
                ev[split] = evaluate(model, tokenizer, data, args, step, split, predictions)
                sync(args.device)
                times[f"{split}_s"] = time.perf_counter() - before
            metrics.write(json.dumps(dict(step=step, seed=args.seed, lr=args.lr, rank=args.rank,
                                          model=args.model, revision=args.revision, task=args.task,
                                          updates=args.updates, max_length=args.max_length, batch_size=args.batch_size,
                                          eval_batch_size=args.eval_batch_size, lr_schedule=args.lr_schedule,
                                          **ev), allow_nan=False) + "\n")
            metrics.flush()
            predictions.flush()
            print(json.dumps(dict(event="milestone_timing", step=step, train_since_previous_s=train_elapsed, **times)),
                  file=sys.stderr, flush=True)
            tick = time.perf_counter()
        if step == args.updates:
            break
        model.train()
        optimizer.zero_grad(set_to_none=True)
        backward_update(model, pairs_for_update(next(sequence), eos), eos, args)
        optimizer.step()
        if schedule:
            schedule.step()


def load_tokenizer(root):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    if tokenizer.eos_token_id is None:
        raise ValueError("pinned tokenizer has no EOS token")
    return tokenizer


def load_model(root, args):
    import torch
    from transformers import AutoModelForCausalLM

    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(root, local_files_only=True, trust_remote_code=False,
                                                use_safetensors=True, dtype=torch.bfloat16).to(args.device)
    return adapter(model, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--model", choices=REVISIONS, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--lr", type=float, choices=(5e-5, 2e-4), required=True)
    parser.add_argument("--rank", type=int, choices=(8, 32), required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--updates", type=int, default=512)
    parser.add_argument("--train-microbatch-tokens", type=int, default=1024)
    parser.add_argument("--eval-microbatch-tokens", type=int, default=2048)
    parser.add_argument("--score-microbatch-tokens", type=int, default=512)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.device = "cuda"
    args.max_length, args.batch_size, args.eval_batch_size = 960, 8, 16
    args.lr_schedule, args.milestone_every = "cosine", 32
    args.use_default_bos = args.model == "allenai/OLMo-2-1124-7B"
    args.revision = REVISIONS[args.model]
    if min(args.updates, args.train_microbatch_tokens, args.eval_microbatch_tokens,
           args.score_microbatch_tokens) < 1:
        parser.error("update and microbatch budgets must be positive")
    splits = read_splits(args.splits)
    expected = (1000, 400, 496 if args.task == "openbookqa" else 800)
    if tuple(map(len, splits)) != expected:
        raise ValueError(f"expected train, validation and test split sizes: {expected}")
    tokenizer = load_tokenizer(args.snapshot)
    prepared = prepare_bos(tokenizer, prepare(tokenizer, splits, args.max_length), args)
    model = load_model(args.snapshot, args)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/"milestones.jsonl").open("x") as metrics, (args.output/"predictions.jsonl").open("x") as predictions:
        fit(model, tokenizer, prepared, args, metrics, predictions)


if __name__ == "__main__":
    main()
