import json
import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from importlib.resources import files
from types import MappingProxyType
from typing import Literal

MAX_INPUT_LENGTH = 1200
MAX_ITEMS = 20


class InputError(ValueError):
    """The request is outside the supported input contract."""


class ExtractionError(ValueError):
    """The model did not return valid, grounded meal data."""


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def validate_input(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise InputError("Enter a meal with foods and amounts.")
    if len(text) > MAX_INPUT_LENGTH:
        raise InputError(f"Use at most {MAX_INPUT_LENGTH} characters.")
    return text.strip()


@dataclass(frozen=True)
class Mention:
    food: str
    quantity: Decimal | None
    unit: str | None

    def as_dict(self) -> dict:
        return {"food": self.food, "quantity": decimal_text(self.quantity), "unit": self.unit}


def decimal_text(value: Decimal | None) -> str | None:
    return None if value is None else format(value, "f")


def display(value: Decimal) -> str:
    return str(value.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def parse_model_json(raw: str) -> tuple[Mention, ...]:
    """Accept only the promised JSON schema. Never recover data from malformed output."""
    try:
        obj = json.loads(raw, parse_float=Decimal, parse_int=Decimal)
    except (ValueError, TypeError) as exc:
        raise ExtractionError("Model output is not a JSON object.") from exc
    if not isinstance(obj, dict) or set(obj) != {"items"} or not isinstance(obj["items"], list):
        raise ExtractionError("Expected exactly one items array.")
    if len(obj["items"]) > MAX_ITEMS:
        raise ExtractionError(f"At most {MAX_ITEMS} foods are supported.")
    mentions = []
    for item in obj["items"]:
        if not isinstance(item, dict) or set(item) != {"food", "quantity", "unit"}:
            raise ExtractionError("Every item must have food, quantity and unit only.")
        food, quantity, unit = item["food"], item["quantity"], item["unit"]
        if not isinstance(food, str) or not food.strip() or len(food) > 160:
            raise ExtractionError("Each food must be a short nonempty string.")
        if quantity is not None and (
            not isinstance(quantity, Decimal)
            or not quantity.is_finite()
            or not Decimal("0.000001") <= quantity <= Decimal("1000000")
        ):
            raise ExtractionError(
                "Quantities must be finite JSON numbers from 0.000001 to 1000000, or null."
            )
        if unit is not None and (not isinstance(unit, str) or not unit.strip() or len(unit) > 80):
            raise ExtractionError("Units must be short strings or null.")
        mentions.append(Mention(food.strip(), quantity, None if unit is None else normalize(unit)))
    return tuple(mentions)


def parse_extraction(raw: str, text: str) -> tuple[Mention, ...]:
    """Validate the schema and reject foods absent from the application input."""
    mentions = parse_model_json(raw)
    for mention in mentions:
        if not re.search(
            r"(?<!\w)" + re.escape(normalize(mention.food)) + r"(?!\w)", normalize(text)
        ):
            raise ExtractionError(f"Model invented a food absent from the input: {mention.food}.")
    return mentions


@dataclass(frozen=True)
class Portion:
    grams_per_unit: Decimal
    source_id: str
    source_modifier: str


@dataclass(frozen=True)
class Food:
    fdc_id: str
    name: str
    description: str
    kcal_per_100g: Decimal
    portions: MappingProxyType


class Catalog:
    """Exact aliases prevent prepared foods from inheriting another food's energy."""

    def __init__(self, data: dict):
        aliases = {}
        self.source = data["source"]
        self.foods = tuple(self._food(row, aliases) for row in data["foods"])
        self.aliases = MappingProxyType(aliases)

    @staticmethod
    def _food(row: dict, aliases: dict) -> Food:
        portions = {}
        for portion in row["portions"]:
            unit = Portion(
                Decimal(portion["source_grams"]) / Decimal(portion["source_amount"]),
                portion["source_portion_id"],
                portion["source_modifier"],
            )
            for alias in portion["aliases"]:
                portions[normalize(alias)] = unit
        food = Food(
            row["fdc_id"],
            row["name"],
            row["description"],
            Decimal(row["kcal_per_100g"]),
            MappingProxyType(portions),
        )
        for alias in row["aliases"]:
            key = normalize(alias)
            if key in aliases:
                raise ValueError(f"Duplicate catalog alias: {key}")
            aliases[key] = food
        name_key = normalize(food.name)
        if name_key in aliases and aliases[name_key] is not food:
            raise ValueError(f"Duplicate catalog alias: {name_key}")
        aliases[name_key] = food
        return food

    @classmethod
    def bundled(cls) -> Catalog:
        return cls(
            json.loads(files("calorie_counter.resources").joinpath("catalog.json").read_text())
        )

    def resolve(self, food: str) -> Food | None:
        return self.aliases.get(normalize(food))


@dataclass(frozen=True)
class MealResult:
    status: Literal["complete", "incomplete", "input_error", "model_error"]
    items: tuple[dict, ...] = ()
    total_kcal: str | None = None
    known_subtotal_kcal: str | None = None
    message: str = ""
    raw_output: str | None = None

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "items": list(self.items),
            "total_kcal": self.total_kcal,
            "known_subtotal_kcal": self.known_subtotal_kcal,
            "message": self.message,
            "raw_output": self.raw_output,
        }


def calculate(
    mentions: tuple[Mention, ...], catalog: Catalog, raw: str | None = None
) -> MealResult:
    items = []
    subtotal = Decimal(0)
    for mention in mentions:
        row = mention.as_dict() | {
            "fdc_id": None,
            "grams": None,
            "kcal": None,
            "source_description": None,
            "source_portion_id": None,
        }
        food = catalog.resolve(mention.food)
        grams = None
        reason = None
        if food is None:
            reason = "Food is unknown or ambiguous. Use a listed food with its preparation."
        else:
            row.update(fdc_id=food.fdc_id, source_description=food.description)
            if mention.quantity is None:
                reason = "Amount is missing. Provide grams or a supported source measure."
            elif mention.unit in {"g", "gram", "grams", "kg", "kilogram", "kilograms"}:
                grams = mention.quantity * (1000 if mention.unit.startswith("k") else 1)
            elif mention.unit in food.portions:
                portion = food.portions[mention.unit]
                grams = mention.quantity * portion.grams_per_unit
                row["source_portion_id"] = portion.source_id
            else:
                reason = "Unit is missing or unsupported for this food. Provide grams."
        if grams is not None:
            energy = grams * food.kcal_per_100g / 100
            subtotal += energy
            row.update(grams=decimal_text(grams), kcal=display(energy))
        row["uncounted_reason"] = reason
        items.append(row)
    complete = bool(items) and all(row["uncounted_reason"] is None for row in items)
    return MealResult(
        "complete" if complete else "incomplete",
        tuple(items),
        display(subtotal) if complete else None,
        display(subtotal),
        "Estimated total using USDA generic food averages."
        if complete
        else "Incomplete meal. The known subtotal excludes uncounted foods. "
        "Add grams or clarify foods.",
        raw,
    )
