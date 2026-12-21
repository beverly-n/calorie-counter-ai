import json

import pytest
from lmformatenforcer import JsonSchemaParser

from calorie_counter.domain import ExtractionError, InputError, parse_extraction
from calorie_counter.structured import extraction_schema


def accepts(schema, value):
    parser = JsonSchemaParser(schema)
    for character in json.dumps(value):
        if character not in parser.get_allowed_characters():
            return False
        parser = parser.add_character(character)
    return parser.can_end()


def item(food, quantity=1, unit="medium"):
    return {"items": [{"food": food, "quantity": quantity, "unit": unit}]}


def test_retry_grammar_requires_full_words_and_explicit_measure():
    schema = extraction_schema("1 medium banana")
    assert accepts(schema, item("banana"))
    assert not accepts(schema, item("ba"))
    assert not accepts(schema, item("banana", unit="banana"))
    assert not accepts(schema, item("banana", unit="g"))
    assert not accepts(schema, {"items": [], "note": "extra"})


def test_retry_grammar_keeps_unknown_literal_foods_and_modifiers_available():
    schema = extraction_schema("100 g mystery stew with sauce")
    assert accepts(schema, item("mystery stew with sauce", 100, "g"))
    assert not accepts(schema, item("banana", 100, "g"))
    assert not accepts(schema, item("mystery stew", 100, "kg"))


def test_retry_grammar_does_not_supply_or_repair_amounts():
    schema = extraction_schema("200 g whole milk")
    wrong = item("whole milk", 20, "g")
    assert accepts(schema, wrong)
    with pytest.raises(ExtractionError, match="amount or unit"):
        parse_extraction(json.dumps(wrong), "200 g whole milk")
    assert accepts(schema, item("whole milk", None, None))


def test_retry_schema_without_units_or_words_has_no_unbounded_enum():
    no_units = extraction_schema("some banana")
    assert accepts(no_units, item("banana", None, None))
    assert not accepts(no_units, item("banana", 100, "g"))
    with pytest.raises(ValueError, match="No literal food words"):
        extraction_schema("?!")


def test_retry_schema_preserves_case_hyphens_and_food_size_bounds():
    schema = extraction_schema("1 LARGE hard-boiled egg")
    assert accepts(schema, item("hard-boiled egg", 1, "large"))
    assert accepts(schema, item("LARGE hard-boiled egg", 1, "large"))
    assert all(
        len(food) <= 160
        for food in schema["properties"]["items"]["items"]["properties"]["food"]["enum"]
    )
    with pytest.raises(InputError):
        extraction_schema("x" * 1201)


class CharacterTokenizer:
    all_special_ids = [128]
    eos_token_id = 128

    def __len__(self):
        return 129

    def encode(self, text, **kwargs):
        return [ord(character) for character in text]

    def decode(self, tokens):
        return "".join(chr(token) for token in tokens if token != 128)


@pytest.mark.parametrize("backend", ["mlx", "transformers"])
def test_retry_mask_uses_full_prompt_then_tracks_generated_tokens_and_resets(monkeypatch, backend):
    import sys
    from types import ModuleType

    import numpy as np

    from calorie_counter.structured import build_tokenizer_data, retry_processor

    mx = ModuleType("mlx.core")
    mx.full, mx.array = np.full, np.array
    monkeypatch.setitem(sys.modules, "mlx", ModuleType("mlx"))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    torch = ModuleType("torch")
    torch.full_like = np.full_like
    monkeypatch.setitem(sys.modules, "torch", torch)
    data = build_tokenizer_data(CharacterTokenizer())
    first = retry_processor(data, "1 medium banana", backend)
    prefix = [900, 901, 902]

    def masked(processor, tokens):
        ids = np.array(tokens if backend == "mlx" else [tokens])
        return processor(ids, np.zeros((1, 129)))[0]

    assert np.isfinite(masked(first, prefix)[ord("{")])
    assert not np.isfinite(masked(first, prefix)[128])
    for character in json.dumps(item("banana")):
        assert np.isfinite(masked(first, prefix)[ord(character)])
        prefix.append(ord(character))
    assert np.isfinite(masked(first, prefix)[128])

    fresh = retry_processor(data, "1 large hard-boiled egg", backend)
    assert not np.isfinite(masked(fresh, [900, 901, 902])[128])
    assert np.isfinite(masked(fresh, [900, 901, 902])[ord("{")])
    prefix = [900, 901, 902]
    for character in json.dumps(item("hard-boiled egg", 1, "large")):
        assert np.isfinite(masked(fresh, prefix)[ord(character)])
        prefix.append(ord(character))
    assert np.isfinite(masked(fresh, prefix)[128])


def test_retry_processor_rejects_unknown_backend():
    from calorie_counter.structured import build_tokenizer_data, retry_processor

    with pytest.raises(ValueError, match="Unsupported"):
        retry_processor(build_tokenizer_data(CharacterTokenizer()), "100 g banana", "unknown")


def test_retry_schema_excludes_overlong_literal_food_spans():
    schema = extraction_schema("x" * 170 + " banana")
    foods = schema["properties"]["items"]["items"]["properties"]["food"]["enum"]
    assert foods == ["banana"]


@pytest.mark.parametrize(
    "meal,food,quantity,unit",
    [
        ("100g grilled chicken breast", "grilled chicken breast", 100, "g"),
        (".1kg cooked white rice", "cooked white rice", 0.1, "kg"),
        ("1cup cooked white rice", "cooked white rice", 1, "cup"),
        ("1 LARGE hard-boiled egg", "hard-boiled egg", 1, "large"),
    ],
)
def test_retry_grammar_accepts_units_adjacent_to_numbers(meal, food, quantity, unit):
    response = item(food, quantity, unit)
    assert accepts(extraction_schema(meal), response)
    assert parse_extraction(json.dumps(response), meal)


@pytest.mark.parametrize(
    "meal,food,unit",
    [
        ("some eggs", "eggs", "g"),
        ("an enlarged banana", "banana", "large"),
        ("some cupcakes", "cupcakes", "cup"),
    ],
)
def test_retry_grammar_never_finds_units_inside_words(meal, food, unit):
    assert not accepts(extraction_schema(meal), item(food, 1, unit))
