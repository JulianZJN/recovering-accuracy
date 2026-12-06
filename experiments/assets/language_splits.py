"""Deterministically rebuild the six multiple-choice data splits."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import re
from zipfile import ZipFile
import unicodedata

SPLITS = ("train", "val", "test")
COUNTS = {"train": 1000, "val": 400, "test": 800}
# Preserve the serialized bytes used by the original split hashes.
INITIAL_SPLIT_SALT = bytes.fromhex('66352d676174652d32303236313132392d7631').decode('ascii')
POOL_SPLIT_SALT = bytes.fromhex('67312d6c6c6d2d66756c6c2d76312d3230323631313330').decode('ascii')
INITIAL_SPLIT_HASHES = {'arc_challenge': ('6d6151a47f2282a3ea7f972d35b7a4310da3b25c33b6a532cad31d4e29cc62b4',
                   '57898a6cccfa8e18147e7bc8ecc757c0d5ecd23dc86fb201fe70661c5c5c85fc',
                   '98015971b4723f8a0f75ef8858ad0d88a3da0f0331d4905d84c80e3eb7a806d6'),
 'medqa': ('b20ce1f390f28c29d3d18973539ce30026c44eaa8fd350ffa39cf64f8f5556e1',
           '1dba1e5e7dc1c31082eba65e22228120017458bc8eaa2652244a1df7b7da44bb',
           '158d0a9ffbda94bf800a26b824d3c4a96bdd89795403523182595fb305dac386')}


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def order_key(*values):
    return sha(json.dumps((INITIAL_SPLIT_SALT, *values), ensure_ascii=False).encode())


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def parse_choices(task, row):
    if task == "arc_challenge":
        options = dict(zip(row["choices"]["label"], row["choices"]["text"], strict=True))
        key = row["answerKey"]
    else:
        options = row["options"]
        if isinstance(options, list):
            options = {item["key"]: item["value"] for item in options}
        key = row["answer_idx"]
        if options.get(key) != row["answer"]:
            return None
    if key not in options or not 2 <= len(options) <= 5 or any(not normalized(v) for v in options.values()):
        return None
    if len(set(map(normalized, options.values()))) != len(options):
        return None
    return options, key


def candidates(task, role, raw):
    by_question = defaultdict(list)
    for index, row in enumerate(raw):
        q = row["question"].strip()
        choices = parse_choices(task, row)
        if not normalized(q) or choices is None:
            continue
        options, gold = choices
        identifier = f"{task}:{role}:{row.get('id') or index}"
        order = sorted(options, key=lambda key: (order_key(identifier, "option", key), key))
        group = sha(normalized(q).encode())
        item = dict(id=identifier, group=group, question=q, choices=[options[k] for k in order],
                    answer=order.index(gold), source_role=role, source_index=index)
        by_question[group].append((item, normalized(options[gold])))
    return [entries[0][0] for entries in by_question.values() if len({label for _, label in entries}) == 1]


def take(rows, task, label, n):
    if len(rows) < n:
        raise ValueError(f"{task}/{label}: only {len(rows)} eligible; need {n}")
    return sorted(rows, key=lambda row: (order_key(task, label, row["id"]), row["id"]))[:n]


def anchored_split(task, sources):
    import pyarrow.parquet as pq

    pool = {role: candidates(task, role, pq.read_table(path).to_pylist()) for role, path, _ in sources}
    # Give the entire official test pool priority, then official dev.
    held_test = {row["group"] for row in pool["test"]}
    dev = [row for row in pool["validation"] if row["group"] not in held_test]
    held_dev = {row["group"] for row in dev}
    train = [row for row in pool["train"] if row["group"] not in held_test | held_dev]
    val = take(dev, task, "validation", min(len(dev), COUNTS["val"]))
    extra = COUNTS["val"] - len(val)
    if extra and task != "arc_challenge":
        raise ValueError(f"{task}: official validation does not supply the required partition size")
    backfill = take(train, task, "validation_backfill", extra)
    excluded = {row["group"] for row in backfill}
    selected = {
        "train": take([row for row in train if row["group"] not in excluded], task, "train", COUNTS["train"]),
        "val": val + backfill,
        "test": take(pool["test"], task, "test", COUNTS["test"]),
    }
    groups = [{row["group"] for row in selected[s]} for s in SPLITS]
    if any(len(g) != COUNTS[s] for g, s in zip(groups, SPLITS)) or len(set.union(*groups)) != sum(COUNTS.values()):
        raise ValueError(f"{task}: duplicate or overlapping prompt groups")
    return selected


@dataclass(frozen=True)
class Item:
    row: dict
    stem: str
    gold: str

    @property
    def group(self):
        return self.row["group"]

    @property
    def id(self):
        return self.row["id"]


def rank_key(*values):
    return sha(json_bytes((POOL_SPLIT_SALT, *values)))


def load_rows(path):
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            text = archive.read("FinancialPhraseBank-v1.0/Sentences_AllAgree.txt").decode("latin-1")
        return [dict(zip(("sentence", "label"), line.rsplit("@", 1), strict=True)) for line in text.splitlines()]
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def parse(task, role, index, record):
    rid = f"{task}:{role}:{record.get('id') or index}"
    stem = normalized(record.get("question") or record.get("question_stem") or record.get("sentence") or "")
    question = (record.get("question") or record.get("question_stem") or record.get("sentence") or "").strip()
    if not stem:
        return None
    group = stem
    if task == "boolq":
        if type(record["answer"]) is not bool or not normalized(record["passage"]):
            return None
        group = normalized(record["passage"])
        question = f"Passage:\n{record['passage'].strip()}\n\nQuestion:\n{question}"
        options, key = {"true": "Yes", "false": "No"}, str(record["answer"]).lower()
    elif task == "sciq":
        options = {"correct": record["correct_answer"], **{str(i): record[f"distractor{i}"] for i in (1, 2, 3)}}
        key = "correct"
    elif task == "openbookqa":
        options = dict(zip(record["choices"]["label"], record["choices"]["text"], strict=True))
        key = record["answerKey"]
    elif task == "financial_phrasebank":
        options = {s: s for s in ("positive", "neutral", "negative")}
        key = record["label"].strip()
        group = re.sub(r"\d+(?:[.,]\d+)*", "<num>", stem)
    else:
        raise ValueError(task)
    if (key not in options or not 2 <= len(options) <= 5 or any(not normalized(v) for v in options.values())
            or len(set(map(normalized, options.values()))) != len(options)):
        return None
    keys = sorted(options, key=lambda k: (rank_key(rid, "option", k), k))
    return Item(dict(id=rid, group=sha(group.encode()), question=question, choices=[options[k] for k in keys],
                     answer=keys.index(key), source_role=role, source_index=index), stem, normalized(options[key]))


def source_pool(task, role, path):
    raw = load_rows(path)
    exact = defaultdict(list)
    invalid = 0
    for i, row in enumerate(raw):
        x = parse(task, role, i, row)
        if x is None:
            invalid += 1
        else:
            exact[x.stem].append(x)
    # Conflicting gold labels (or a conflicting passage for the same BoolQ stem) are excluded.
    same = {key: group for key, group in exact.items()
            if len({(x.gold, x.group) for x in group}) == 1}
    pool = [min(group, key=lambda x: (rank_key(task, role, "duplicate", x.id), x.id)) for group in same.values()]
    return pool, dict(raw=len(raw), invalid=invalid, conflicting=len(exact)-len(same),
                      unique=len(pool), groups=len({x.group for x in pool}))


def ordered(rows, task, key):
    return sorted(rows, key=lambda x: (rank_key(task, key, x.id), x.id))


def group_representatives(rows, task, role, exclude_conflicts=False):
    groups = defaultdict(list)
    for row in rows:
        groups[row.group].append(row)
    conflicts = sum(len({x.gold for x in items}) > 1 for items in groups.values()) if exclude_conflicts else 0
    reps = [ordered(items, task, f"{role}_representative")[0] for items in groups.values()
            if not exclude_conflicts or len({x.gold for x in items}) == 1]
    return reps, conflicts


def pick(rows, task, split, n):
    if len(rows) < n:
        raise ValueError(f"{task}/{split}: {len(rows)} eligible for {n}")
    return ordered(rows, task, split)[:n]


def remove_overlap(rows, holdout):
    groups, stems = {x.group for x in holdout}, {x.stem for x in holdout}
    return [x for x in rows if x.group not in groups and x.stem not in stems]


def fpb_stratified(rows, task, role, n):
    by_label = defaultdict(list)
    for x in rows:
        by_label[x.gold].append(x)
    if len(rows) < n or set(by_label) != {"negative", "neutral", "positive"}:
        raise ValueError(f"{task}/{role}: inadequate class-aware template groups")
    base = {k: (len(v)*n)//len(rows) for k, v in by_label.items()}
    remainders = sorted(by_label, key=lambda k: (-(len(by_label[k])*n % len(rows)), k))
    for k in remainders[:n-sum(base.values())]:
        base[k] += 1
    return ordered([x for k, group in by_label.items() for x in pick(group, task, f"{role}:{k}", base[k])], task, role)


def select(task, pools):
    notes = {}
    if task == "financial_phrasebank":
        pool, mixed = group_representatives(pools["all_agree"], task, "all_agree", exclude_conflicts=True)
        notes.update(mixed_label_templates_dropped=mixed, usable_template_groups=len(pool))
        selected = {}
        for role in ("test", "val", "train"):
            selected[role] = fpb_stratified(pool, task, role, COUNTS[role])
            pool = remove_overlap(pool, selected[role])
        return selected, notes
    if task == "boolq":
        labeled_test = pools["validation"]
        train = remove_overlap(pools["train"], labeled_test)
        notes.update(shared_passages=len({x.group for x in pools["train"]} & {x.group for x in labeled_test}),
                     excluded_train_rows_vs_entire_public_dev=len(pools["train"])-len(train))
        train, _ = group_representatives(train, task, "train")
        test, _ = group_representatives(labeled_test, task, "public_validation")
        val = pick(train, task, "train_derived_val", COUNTS["val"])
        return {"train": pick(remove_overlap(train, val), task, "train", COUNTS["train"]), "val": val,
                "test": pick(test, task, "test", COUNTS["test"])}, notes
    test = pools["test"]
    train = remove_overlap(pools["train"], test)
    notes["excluded_train_rows_vs_entire_official_test"] = len(pools["train"])-len(train)
    if "validation" in pools:
        dev = remove_overlap(pools["validation"], test)
        updated = remove_overlap(train, dev)
        notes.update(excluded_dev_rows_vs_entire_official_test=len(pools["validation"])-len(dev),
                     excluded_train_rows_vs_entire_eligible_official_dev=len(train)-len(updated))
        train = updated
        val = pick(dev, task, "val", COUNTS["val"])
    else:
        val = pick(train, task, "train_derived_val", COUNTS["val"])
        train = remove_overlap(train, val)
    if task == "openbookqa" and len(test) != 496:
        raise ValueError(f"OpenBookQA usable test denominator {len(test)} != approved 496")
    n_test = 496 if task == "openbookqa" else COUNTS["test"]
    return {"train": pick(train, task, "train", COUNTS["train"]), "val": val,
            "test": pick(test, task, "test", n_test)}, notes


def inspect_splits(task, raw, group_unique):
    groups, prompts, ids = set(), set(), set()
    report = {}
    for role in SPLITS:
        rows = [json.loads(line) for line in raw[role].splitlines()]
        split_groups = {x["group"] for x in rows}
        split_prompts = {normalized(x["question"]) for x in rows}
        split_ids = {x["id"] for x in rows}
        expected = 496 if task == "openbookqa" and role == "test" else COUNTS[role]
        if (len(rows) != expected or len(split_ids) != expected or len(split_prompts) != expected
                or (group_unique and len(split_groups) != expected)
                or groups & split_groups or prompts & split_prompts or ids & split_ids):
            raise ValueError(f"{task}/{role}: count, unique rows or split isolation failed")
        groups.update(split_groups)
        prompts.update(split_prompts)
        ids.update(split_ids)
        info = dict(count=len(rows), sha256=sha(raw[role]), bytes=len(raw[role]), groups=len(split_groups),
                    source_roles=dict(Counter(x["source_role"] for x in rows)))
        info["option_count_histogram"] = dict(Counter(str(len(x["choices"])) for x in rows))
        info["answer_index_histogram"] = dict(Counter(str(x["answer"]) for x in rows))
        if task in ("boolq", "financial_phrasebank"):
            info["native_class_histogram"] = dict(Counter(x["choices"][x["answer"]] for x in rows))
        if task == "medqa" and any(len(x["choices"]) != 4 for x in rows):
            raise ValueError("MedQA is not exclusively four-option")
        report[role] = info
    return report


def prepare(task, inputs, output):
    if task in INITIAL_SPLIT_HASHES:
        selected = anchored_split(task, [(role, path, None) for role, path in inputs.items()])
        raw = {role: b"".join(map(json_bytes, rows)) for role, rows in selected.items()}
        for role, expected in zip(SPLITS, INITIAL_SPLIT_HASHES[task], strict=True):
            if sha(raw[role]) != expected:
                raise ValueError(f"Frozen source split differs: {task}/{role}")
    else:
        pools = {role: source_pool(task, role, path)[0] for role, path in inputs.items()}
        selected, _ = select(task, pools)
        raw = {role: b"".join(json_bytes(row.row) for row in rows) for role, rows in selected.items()}
    inspect_splits(task, raw, group_unique=True)
    output.mkdir(parents=True, exist_ok=False)
    for role, payload in raw.items():
        (output / f"{role}.jsonl").write_bytes(payload)
