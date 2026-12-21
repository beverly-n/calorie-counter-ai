import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from fractions import Fraction
from pathlib import Path

from calorie_counter.domain import normalize
from calorie_counter.runtime import SYSTEM_PROMPT, messages

TASTE_COMMIT = "80bb783f521023db9193a90202fa9339afc8f678"
TASTE_SHA256 = "e5d455b5ea4073e47220a7047a6d02d5fd07522b26f3a86336220ddd1868f2e4"
TASTE_URL = f"https://raw.githubusercontent.com/taisti/TASTEset/{TASTE_COMMIT}/data/TASTEset.csv"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_key(text: str) -> str:
    return " ".join(re.findall(r"\w+(?:[./]\w+)*", normalize(text)))


def target_key(items: list[dict]) -> str:
    return json.dumps(
        sorted((normalize(i["food"]), str(i["quantity"]), i["unit"] or "") for i in items),
        ensure_ascii=False,
    )


def quantity_value(text: str) -> int | float:
    try:
        value = Fraction(text.strip())
    except ValueError:
        if len(text.strip()) != 1:
            raise ValueError("Ambiguous quantity") from None
        try:
            value = Fraction(unicodedata.numeric(text.strip())).limit_denominator(100)
        except TypeError, ValueError:
            raise ValueError("Ambiguous quantity") from None
    if value <= 0 or value.denominator not in {1, 2, 4, 5, 8, 10, 20, 25, 100}:
        raise ValueError("Unsupported quantity")
    return int(value) if value.denominator == 1 else float(value)


def taste_examples(source: Path) -> tuple[list[dict], dict]:
    if digest(source) != TASTE_SHA256:
        raise ValueError("TASTEset checksum differs from the pinned source.")
    examples, counts = [], Counter()
    with source.open(newline="", encoding="utf-8") as handle:
        for row_id, row in enumerate(csv.DictReader(handle), 1):
            text = row["ingredients"]
            entities = json.loads(row["ingredients_entities"])
            if any(text[e["start"] : e["end"]] != e["entity"] for e in entities):
                counts["recipes_with_broken_spans"] += 1
                continue
            group = "taste:" + hashlib.sha256(text.encode()).hexdigest()[:16]
            offset = 0
            for line_id, line in enumerate(text.splitlines(keepends=True), 1):
                start, end = offset, offset + len(line)
                offset = end
                spans = [e for e in entities if start <= e["start"] < end]
                by_type = {
                    kind: [e for e in spans if e["type"] == kind]
                    for kind in ("FOOD", "QUANTITY", "UNIT")
                }
                if (
                    len(by_type["FOOD"]) != 1
                    or len(by_type["QUANTITY"]) != 1
                    or len(by_type["UNIT"]) > 1
                    or any(e["type"] not in by_type or e["end"] > end for e in spans)
                ):
                    counts["complex_lines"] += 1
                    continue
                covered = set()
                overlap = False
                for span in spans:
                    indexes = set(range(span["start"] - start, span["end"] - start))
                    overlap |= bool(indexes & covered)
                    covered |= indexes
                residual = "".join(c for pos, c in enumerate(line) if pos not in covered)
                if overlap or residual.strip():
                    counts["unannotated_or_overlapping_lines"] += 1
                    continue
                try:
                    quantity = quantity_value(by_type["QUANTITY"][0]["entity"])
                except ValueError:
                    counts["ambiguous_quantity_lines"] += 1
                    continue
                food = by_type["FOOD"][0]["entity"]
                unit = by_type["UNIT"][0]["entity"] if by_type["UNIT"] else None
                examples.append(
                    {
                        "group": group,
                        "source": "TASTEset",
                        "source_id": f"recipe-row-{row_id}:line-{line_id}",
                        "text": line.strip(),
                        "items": [
                            {
                                "food": food,
                                "quantity": quantity,
                                "unit": normalize(unit) if unit else None,
                            }
                        ],
                    }
                )
    counts["selected_lines_before_dedup"] = len(examples)
    return examples, dict(counts)


def authored_examples() -> list[dict]:
    """Bounded assistant-authored domain coverage, separate from source annotations."""
    foods = [
        "dry oats",
        "cooked white rice",
        "roasted chicken breast",
        "whole milk",
        "plain whole-milk yogurt",
        "raw apple with skin",
        "raw banana",
        "hard-boiled egg",
        "whole-wheat bread",
        "smooth peanut butter with salt",
    ]
    examples = []
    for index, food in enumerate(foods):
        for grams in (25, 60, 110, 175, 240, 325):
            item = {"food": food, "quantity": grams, "unit": "g"}
            for text in (f"{grams} g {food}", f"I ate {grams} g {food}."):
                examples.append(
                    {
                        "group": f"authored:{index}:{grams}",
                        "source": "assistant",
                        "source_id": f"grams-{index}-{grams}",
                        "text": text,
                        "items": [item],
                    }
                )
    for index in range(20):
        first, second = foods[index % 10], foods[(index + 3) % 10]
        first_q, second_q = 35 + index * 4, 65 + index * 3
        items = [
            {"food": first, "quantity": first_q, "unit": "g"},
            {"food": second, "quantity": second_q, "unit": "g"},
        ]
        for connector in (" and ", " plus "):
            examples.append(
                {
                    "group": f"authored:pair:{index}",
                    "source": "assistant",
                    "source_id": f"pair-{index}",
                    "text": f"{first_q} g {first}{connector}{second_q} g {second}",
                    "items": items,
                }
            )
    extra = [
        ("some dry oats", [{"food": "dry oats", "quantity": None, "unit": None}]),
        ("100 g dragon fruit", [{"food": "dragon fruit", "quantity": 100, "unit": "g"}]),
        (
            "2 slices whole-wheat bread",
            [{"food": "whole-wheat bread", "quantity": 2, "unit": "slices"}],
        ),
        ("1 cup whole milk", [{"food": "whole milk", "quantity": 1, "unit": "cup"}]),
        ("1 large hard-boiled egg", [{"food": "hard-boiled egg", "quantity": 1, "unit": "large"}]),
        ("How far away is the moon?", []),
    ]
    for index, (text, items) in enumerate(extra):
        examples.append(
            {
                "group": f"authored:extra:{index}",
                "source": "assistant",
                "source_id": f"extra-{index}",
                "text": text,
                "items": items,
            }
        )
    return examples


def partition(examples: list[dict], heldout: list[dict], seed: int = 42) -> tuple[dict, dict]:
    groups = sorted({row["group"] for row in examples})
    random.Random(seed).shuffle(groups)
    n_valid = max(1, len(groups) // 10)
    group_split = {
        group: "valid" if index < n_valid else "train" for index, group in enumerate(groups)
    }
    splits = {"train": [], "valid": []}
    heldout_keys = {input_key(row["text"]) for row in heldout}
    heldout_targets = {target_key(row.get("items", [])) for row in heldout}
    blocked_groups = {
        row["group"]
        for row in examples
        if input_key(row["text"]) in heldout_keys or target_key(row["items"]) in heldout_targets
    }
    seen = set(heldout_keys)
    dropped = Counter()
    split_priority = {"valid": 0, "train": 1}
    for row in sorted(
        examples,
        key=lambda r: (
            split_priority[group_split[r["group"]]],
            r["group"],
            r["source_id"],
            r["text"],
        ),
    ):
        split = group_split[row["group"]]
        key = input_key(row["text"])
        if row["group"] in blocked_groups:
            dropped["frozen_meal_overlap"] += 1
        elif key in seen:
            dropped["normalized_duplicate_input"] += 1
        else:
            seen.add(key)
            splits[split].append(row)
    train_groups = {row["group"] for row in splits["train"]}
    valid_groups = {row["group"] for row in splits["valid"]}
    train_inputs = {input_key(row["text"]) for row in splits["train"]}
    valid_inputs = {input_key(row["text"]) for row in splits["valid"]}
    assert not train_groups & valid_groups
    assert not train_inputs & valid_inputs
    assert not (train_inputs | valid_inputs) & heldout_keys
    return splits, {
        "seed": seed,
        "split_policy": "recipe/meal groups before derived variants",
        "train_valid_group_overlap": 0,
        "train_valid_normalized_input_overlap": 0,
        "frozen_normalized_input_overlap": 0,
        "dropped": dict(dropped),
    }


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def prepare(source: Path, heldout_path: Path, output: Path, seed: int = 42) -> dict:
    source_rows, counts = taste_examples(source)
    frozen = read_jsonl(heldout_path)
    splits, audit = partition(source_rows + authored_examples(), frozen, seed)
    if not all(splits.values()):
        raise ValueError("Both train and validation partitions need examples.")
    output.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        chats = [
            {
                "messages": messages(row["text"])
                + [
                    {
                        "role": "assistant",
                        "content": json.dumps({"items": row["items"]}, ensure_ascii=False),
                    }
                ]
            }
            for row in rows
        ]
        (output / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in chats)
        )
        (output / f"{split}.provenance.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        )
    manifest = {
        "source_url": TASTE_URL,
        "source_commit": TASTE_COMMIT,
        "source_sha256": digest(source),
        "source_selection": counts,
        "assistant_authored_examples_before_filtering": len(authored_examples()),
        "heldout_sha256": digest(heldout_path),
        "heldout_cases": len(frozen),
        "prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "audit": audit,
        "counts": {key: len(value) for key, value in splits.items()},
        "files": {p.name: digest(p) for p in output.glob("*.jsonl")},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
