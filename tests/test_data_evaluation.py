import json
from itertools import permutations
from pathlib import Path

import pytest
from test_service_app import FixedModel

from calorie_counter.data import (
    authored_examples,
    input_key,
    partition,
    prepare,
    quantity_value,
    taste_examples,
)
from calorie_counter.evaluation import evaluate, evaluate_file, expected_application, score_items
from calorie_counter.service import MealService


def item(food="banana", quantity=100, unit="g"):
    return {"food": food, "quantity": quantity, "unit": unit}


def test_recipe_groups_precede_variants_and_cross_recipe_duplicates_do_not_leak():
    examples = [
        {"group": f"recipe-{i}", "source_id": str(i), "text": text, "items": [item(quantity=i + 1)]}
        for i in range(25)
        for text in (f"{i + 1} g banana", f"I ate {i + 1} g banana")
    ]
    examples += [
        {
            "group": "recipe-99",
            "source_id": "duplicate",
            "text": " 1 G banana!",
            "items": [item(quantity=1)],
        }
    ]
    heldout = [{"text": "I ate 7 g banana", "items": [item(quantity=7)]}]
    splits, audit = partition(examples, heldout)
    train, valid = splits["train"], splits["valid"]
    assert not {r["group"] for r in train} & {r["group"] for r in valid}
    assert not {input_key(r["text"]) for r in train} & {input_key(r["text"]) for r in valid}
    assert all(r["group"] != "recipe-6" for r in train + valid)
    assert audit["dropped"]["normalized_duplicate_input"] == 1
    assert audit["dropped"]["frozen_meal_overlap"] == 2
    assert partition(examples, heldout) == (splits, audit)


@pytest.mark.parametrize(("text", "expected"), [("2", 2), ("1/2", 0.5), ("½", 0.5), ("0.25", 0.25)])
def test_unambiguous_source_quantities(text, expected):
    assert quantity_value(text) == expected


@pytest.mark.parametrize("text", ["1 1/2", "1-2", "-1", "0", "many", "1/3"])
def test_ambiguous_or_nonfinite_source_quantities_are_excluded(text):
    with pytest.raises(ValueError):
        quantity_value(text)


def test_authored_variants_share_groups_and_do_not_become_source_labels():
    rows = authored_examples()
    assert len(rows) == 166
    assert all(row["source"] == "assistant" for row in rows)
    assert rows[0]["group"] == rows[1]["group"]


def test_source_checksum_mismatch_fails(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("bad")
    with pytest.raises(ValueError, match="checksum"):
        taste_examples(path)


def test_preparation_outputs_chat_records_provenance_and_overlap_audit(tmp_path, monkeypatch):
    from calorie_counter import data

    source = tmp_path / "source.csv"
    source.write_text("not real source")
    monkeypatch.setattr(data, "taste_examples", lambda _: ([], {"excluded": 2}))
    heldout = tmp_path / "heldout.jsonl"
    heldout.write_text(json.dumps({"text": "distinct case", "items": [item(quantity=888)]}) + "\n")
    manifest = prepare(source, heldout, tmp_path / "out")
    assert manifest["heldout_cases"] == 1
    assert manifest["counts"]["train"] > manifest["counts"]["valid"] > 0
    assert manifest["audit"]["train_valid_group_overlap"] == 0
    records = [json.loads(line) for line in (tmp_path / "out/train.jsonl").read_text().splitlines()]
    assert [m["role"] for m in records[0]["messages"]] == ["system", "user", "assistant"]
    assert (tmp_path / "out/train.provenance.jsonl").is_file()


def test_scores_keep_duplicate_counts_false_positives_and_denominators():
    result = score_items(
        [item(quantity=25), item(quantity=100)],
        [item(quantity=100), item(quantity=25), item("tofu")],
    )
    assert result["food_correct"] == 2
    assert result["quantity_correct"] == 2
    assert result["unit_correct"] == 2
    assert result["false_positives"] == 1
    assert result["exact_items"] is False
    wrong = score_items([item()], [item(quantity=50, unit="cup")])
    assert wrong["food_correct"] == 1
    assert wrong["quantity_correct"] == wrong["unit_correct"] == 0
    assert score_items([item()], [])["missed_items"] == 1


def test_duplicate_field_scores_are_independent_of_item_order():
    expected = [item(quantity=1, unit="g"), item(quantity=2, unit="cup")]
    predicted = [item(quantity=1, unit="cup"), item(quantity=3, unit="g")]
    for expected_order in permutations(expected):
        for predicted_order in permutations(predicted):
            score = score_items(expected_order, predicted_order)
            assert score["food_correct"] == 2
            assert score["quantity_correct"] == 1
            assert score["unit_correct"] == 2
            assert score["false_positives"] == score["missed_items"] == 0
            assert score["exact_items"] is False


def test_model_extraction_rates_exclude_input_errors_but_application_rates_include_them():
    model = FixedModel(RuntimeError("generation failed"))
    cases = [
        {"id": "meal", "text": "100 g banana", "items": [item()], "expected_status": "complete"},
        {"id": "empty", "text": "", "items": [], "expected_status": "input_error"},
        {"id": "long", "text": "x" * 1201, "items": [], "expected_status": "input_error"},
    ]
    result = evaluate(MealService(model), cases)
    assert model.calls == 1
    assert result["rates"]["complete_extraction_correct"] == {
        "numerator": 0,
        "denominator": 1,
        "value": 0,
    }
    assert result["rates"]["application_correct"] == {
        "numerator": 2,
        "denominator": 3,
        "value": 2 / 3,
    }
    assert result["case_count"] == 3
    assert result["extraction_case_count"] == 1
    assert all(not row["scores"]["complete_extraction_correct"] for row in result["cases"])


def test_invented_food_is_scored_as_false_positive_without_becoming_app_calories():
    raw = '{"items":[{"food":"tofu","quantity":100,"unit":"g"}]}'
    cases = [
        {
            "id": "invented",
            "text": "100 g banana",
            "items": [item()],
            "expected_status": "complete",
        },
        {
            "id": "literal",
            "text": "100 g tofu",
            "items": [item("tofu")],
            "expected_status": "incomplete",
        },
    ]
    result = evaluate(MealService(FixedModel(raw)), cases)
    assert result["counts"]["predicted_items"] == 2
    assert result["counts"]["false_positives"] == 1
    assert result["counts"]["missed_items"] == 1
    assert result["rates"]["food_precision"] == {
        "numerator": 1,
        "denominator": 2,
        "value": 0.5,
    }
    invented = result["cases"][0]
    assert invented["predicted_items"] == [item("tofu", "100")]
    assert invented["predicted"]["status"] == "model_error"
    assert invented["predicted"]["items"] == []
    assert invented["predicted"]["total_kcal"] is None
    assert invented["predicted"]["known_subtotal_kcal"] is None
    assert invented["predicted"]["raw_output"] == raw
    assert invented["scores"]["parse_failure"] is False
    assert invented["scores"]["grounding_failure"] is True
    assert invented["scores"]["application_correct"] is False


def test_evaluation_records_failures_and_never_counts_them_as_correct_empty_meals():
    cases = [
        {"id": "invalid-output", "text": "weather", "items": [], "expected_status": "incomplete"}
    ]
    result = evaluate(MealService(FixedModel("oops")), cases)
    assert result["counts"]["parse_failure"] == 1
    assert result["counts"]["grounding_failure"] == 0
    assert result["counts"]["model_failure"] == 1
    assert result["rates"]["complete_extraction_correct"]["numerator"] == 0
    assert result["rates"]["food_precision"]["value"] is None
    assert result["cases"][0]["predicted"]["raw_output"] == "oops"


@pytest.mark.parametrize(
    "cases", [[], [{"id": "empty", "text": "", "items": [], "expected_status": "input_error"}]]
)
def test_no_extraction_cases_have_no_model_extraction_rate(cases):
    model = FixedModel("never called")
    result = evaluate(MealService(model), cases)
    assert model.calls == 0
    assert result["rates"]["complete_extraction_correct"] == {
        "numerator": 0,
        "denominator": 0,
        "value": None,
    }
    assert result["rates"]["application_correct"]["denominator"] == len(cases)


def test_evaluation_reports_correct_meal_and_input_error_with_raw_outputs(tmp_path):
    service = MealService(FixedModel('{"items":[{"food":"banana","quantity":100,"unit":"g"}]}'))
    cases = [
        {"id": "meal", "text": "100 g banana", "items": [item()], "expected_status": "complete"},
        {"id": "empty", "text": "", "items": [], "expected_status": "input_error"},
    ]
    path = tmp_path / "cases.jsonl"
    path.write_text("".join(json.dumps(c) + "\n" for c in cases))
    result = evaluate_file(service, path, tmp_path / "out/result.json", {"base": "declared"})
    assert result["rates"]["application_correct"] == {"numerator": 2, "denominator": 2, "value": 1}
    assert result["rates"]["food_recall"]["denominator"] == 1
    assert result["metadata"]["cases_sha256"]
    assert json.loads((tmp_path / "out/result.json").read_text())["case_count"] == 2


def test_frozen_statuses_are_consistent_and_hash_matches():
    from calorie_counter.data import digest, read_jsonl
    from calorie_counter.domain import Catalog

    path = Path("data/heldout.jsonl")
    assert digest(path) == Path("data/heldout.sha256").read_text().split()[0]
    for case in read_jsonl(path):
        assert expected_application(case, Catalog.bundled())["status"] == case["expected_status"]
    with pytest.raises(ValueError):
        expected_application(
            {"id": "bad", "items": [item()], "expected_status": "incomplete"}, Catalog.bundled()
        )


def test_taste_selection_rejects_broken_spans_and_ambiguous_lines(tmp_path, monkeypatch):
    import csv

    from calorie_counter import data

    rows = []
    for text, spans in [
        ("2 g banana\n", [("2", "QUANTITY"), ("g", "UNIT"), ("banana", "FOOD")]),
        ("2 banana\n", [("2", "QUANTITY"), ("banana", "FOOD")]),
        (
            "2 g banana chopped\n",
            [("2", "QUANTITY"), ("g", "UNIT"), ("banana", "FOOD"), ("chopped", "PROCESS")],
        ),
        ("2 g banana!\n", [("2", "QUANTITY"), ("g", "UNIT"), ("banana", "FOOD")]),
        ("1-2 g banana\n", [("1-2", "QUANTITY"), ("g", "UNIT"), ("banana", "FOOD")]),
    ]:
        entities = [
            {"start": text.index(s), "end": text.index(s) + len(s), "entity": s, "type": kind}
            for s, kind in spans
        ]
        rows.append({"ingredients": text, "ingredients_entities": json.dumps(entities)})
    rows.append(
        {
            "ingredients": "bad",
            "ingredients_entities": json.dumps(
                [{"start": 0, "end": 1, "entity": "wrong", "type": "FOOD"}]
            ),
        }
    )
    source = tmp_path / "taste.csv"
    with source.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=["ingredients", "ingredients_entities"])
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(data, "TASTE_SHA256", data.digest(source))
    examples, counts = taste_examples(source)
    assert [r["text"] for r in examples] == ["2 g banana", "2 banana"]
    assert examples[1]["items"][0]["unit"] is None
    assert counts["recipes_with_broken_spans"] == 1
    assert counts["complex_lines"] == 1
    assert counts["unannotated_or_overlapping_lines"] == 1
    assert counts["ambiguous_quantity_lines"] == 1
