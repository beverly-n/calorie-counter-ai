import re

from lmformatenforcer import JsonSchemaParser, TokenEnforcer, TokenEnforcerTokenizerData

from calorie_counter.domain import MAX_ITEMS, UNIT_KEYS, Catalog, validate_input


def extraction_schema(text: str) -> dict:
    text = validate_input(text)
    words = list(re.finditer(r"\b[\w-]+\b", text))
    foods = set()
    for index, start in enumerate(words):
        for end in words[index:]:
            if end.end() - start.start() > 160:
                break
            foods.add(text[start.start() : end.end()])
    if not foods:
        raise ValueError("No literal food words are available for a structured retry.")
    aliases = set(UNIT_KEYS) | {unit for food in Catalog.bundled().foods for unit in food.portions}
    units = sorted(
        unit
        for unit in aliases
        if re.search(r"(?:(?<!\w)|(?<=\d))" + re.escape(unit) + r"(?!\w)", text, re.I)
    )
    unit = {"type": "null"}
    if units:
        unit = {"anyOf": [{"type": "string", "enum": units}, unit]}
    item = {
        "type": "object",
        "properties": {
            "food": {"type": "string", "enum": sorted(foods)},
            "quantity": {"anyOf": [{"type": "number"}, {"type": "null"}]},
            "unit": unit,
        },
        "required": ["food", "quantity", "unit"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"items": {"type": "array", "items": item, "maxItems": MAX_ITEMS}},
        "required": ["items"],
        "additionalProperties": False,
    }


def build_tokenizer_data(tokenizer) -> TokenEnforcerTokenizerData:
    # Adapted from lm-format-enforcer's MIT-licensed tokenizer preprocessing.
    # The license is retained in data/licenses/lm-format-enforcer-MIT.txt.
    zero = tokenizer.encode("0", add_special_tokens=False)[-1]
    special = set(tokenizer.all_special_ids)
    regular = []
    for token_id in range(len(tokenizer)):
        if token_id in special:
            continue
        after_zero = tokenizer.decode([zero, token_id])[1:]
        single = tokenizer.decode([token_id])
        regular.append((token_id, after_zero, len(after_zero) > len(single)))
    return TokenEnforcerTokenizerData(
        regular,
        lambda ids: tokenizer.decode(ids).rstrip("\ufffd"),
        tokenizer.eos_token_id,
        False,
        len(tokenizer),
    )


def retry_processor(tokenizer_data, text: str, backend: str):
    enforcer = TokenEnforcer(tokenizer_data, JsonSchemaParser(extraction_schema(text)))
    if backend == "mlx":
        import mlx.core as mx

        def process(tokens, logits):
            allowed = enforcer.get_allowed_tokens(tokens.tolist()).allowed_tokens
            mask = mx.full(logits.shape, float("-inf"))
            mask[:, mx.array(allowed)] = 0
            return logits + mask

        return process
    if backend != "transformers":
        raise ValueError("Unsupported structured generation backend.")
    import torch

    def process(input_ids, scores):
        mask = torch.full_like(scores, float("-inf"))
        for row, tokens in enumerate(input_ids.tolist()):
            allowed = enforcer.get_allowed_tokens(tokens).allowed_tokens
            mask[row, allowed] = 0
        return scores + mask

    return process
