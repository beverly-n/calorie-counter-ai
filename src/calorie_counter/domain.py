import json
import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from importlib.resources import files
from types import MappingProxyType
from typing import Literal

MAX_INPUT_LENGTH = 1200
MAX_ITEMS = 20
QUANTITY_WORDS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}
FRACTION_CHARACTERS = {
    "¼": "1/4",
    "½": "1/2",
    "¾": "3/4",
    "⅛": "1/8",
    "⅜": "3/8",
    "⅝": "5/8",
    "⅞": "7/8",
}
QUANTITY_PATTERN = (
    r"(?:\d+\s+\d+\s*/\s*\d+|\d+\s*/\s*\d+|\d+(?:\.\d+)?|\.\d+|[¼½¾⅛⅜⅝⅞]|"
    + "|".join(QUANTITY_WORDS)
    + r")"
)
UNIT_GROUPS = (
    ("g", "gram", "grams"),
    ("kg", "kilogram", "kilograms"),
    ("cup", "cups"),
    ("tbsp", "tablespoon", "tablespoons"),
    ("fl oz", "fluid ounce", "fluid ounces"),
    ("quart", "quarts"),
    ("slice", "slices"),
    ("oz", "ounce", "ounces"),
)
UNIT_KEYS = {alias: group[0] for group in UNIT_GROUPS for alias in group}
MASS_GRAMS = {"g": 1, "kg": 1000}
ASSUMPTION_POLICY = "raw-chicken-breast-v1"
_RAW_CHICKEN_DEFAULTS = {
    "chicken breast": "raw chicken breast",
    "chicken breasts": "raw chicken breast",
}
_RAW_CHICKEN_DISCLOSURE = (
    "Assumed raw weight for chicken breast. Uses skinless, boneless meat only."
)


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


@dataclass(frozen=True)
class FoodOccurrence:
    mention: Mention
    start: int
    end: int


@dataclass(frozen=True)
class SourceAmount:
    start: int
    end: int
    quantity: Fraction | None
    unit: str | None

    def matches(self, mention: Mention) -> bool:
        if mention.quantity is None:
            return True
        expected_unit = UNIT_KEYS.get(mention.unit, mention.unit)
        return self.quantity is not None and (
            self.quantity * MASS_GRAMS.get(self.unit, 1)
            == Fraction(mention.quantity) * MASS_GRAMS.get(expected_unit, 1)
        )


def source_quantity(value: str | None) -> Fraction | None:
    if value is None:
        return None
    if value in QUANTITY_WORDS:
        return Fraction(QUANTITY_WORDS[value])
    value = FRACTION_CHARACTERS.get(value, value)
    try:
        mixed = re.fullmatch(r"(\d+)\s+(\d+)\s*/\s*(\d+)", value)
        if mixed:
            return Fraction(mixed[1]) + Fraction(int(mixed[2]), int(mixed[3]))
        return Fraction(value.replace(" ", ""))
    except ValueError, ZeroDivisionError:
        return None


def adjacent_amounts(occurrence: FoodOccurrence, text: str) -> list[SourceAmount]:
    mention = occurrence.mention
    unit = UNIT_KEYS.get(mention.unit, mention.unit)
    aliases = [
        alias
        for alias, key in UNIT_KEYS.items()
        if key == unit or mention.quantity is not None and key in MASS_GRAMS and unit in MASS_GRAMS
    ]
    if mention.unit is not None:
        aliases = aliases or [mention.unit]
        unit_pattern = (
            "(?P<unit>"
            + "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))
            + ")"
        )
    else:
        unit_pattern = ""
    quantity_pattern = "(?P<quantity>" + QUANTITY_PATTERN + ")"
    if mention.quantity is None:
        quantity_pattern = "(?:" + quantity_pattern + r"\s*)?"
    body = quantity_pattern + r"\s*" + unit_pattern + r"(?![\w./+\-−–—±<>=~≈])"
    prefix = re.search(
        r"(?<![\w.,/+\-−–—±<>=~≈])" + body + r"\s*(?:of\s+)?$", text[: occurrence.start]
    )
    suffix = re.match(r"\s*(?::|=|\()?\s*" + body, text[occurrence.end :])
    candidates = []
    for match, offset in ((prefix, 0), (suffix, occurrence.end)):
        if match is None:
            continue
        start, end = match.start() + offset, match.end() + offset
        if re.search(
            r"(?:\b(?:to|or|over|under|about|around|approximately|minus|negative|not|no|without)|"
            r"(?:less|more) than|at (?:least|most)|between \S+ and|[\d¼½¾⅛⅜⅝⅞−–—±<>=~≈+\-])\s*$",
            text[:start],
        ):
            continue
        if offset and not re.match(r"\s*(?:$|[),;.!]|\b(?:and|plus)\b)", text[end:]):
            continue
        raw_unit = match.groupdict().get("unit")
        candidates.append(
            SourceAmount(
                start,
                end,
                source_quantity(match["quantity"]),
                UNIT_KEYS.get(raw_unit, raw_unit),
            )
        )
    return candidates


def parse_extraction(raw: str, text: str) -> tuple[Mention, ...]:
    """Validate model claims against distinct food and adjacent amount spans."""
    mentions = parse_model_json(raw)
    text = normalize(text)
    occurrences = []
    for mention in mentions:
        matches = re.finditer(r"(?<!\w)" + re.escape(normalize(mention.food)) + r"(?!\w)", text)
        match = next(
            (
                match
                for match in matches
                if all(match.end() <= old.start or match.start() >= old.end for old in occurrences)
            ),
            None,
        )
        if match is None:
            raise ExtractionError(
                f"Model invented or repeated a food absent from input: {mention.food}."
            )
        occurrences.append(FoodOccurrence(mention, match.start(), match.end()))
    used_amounts = []
    for occurrence in occurrences:
        mention = occurrence.mention
        if mention.quantity is None and mention.unit is None:
            continue
        candidates = adjacent_amounts(occurrence, text)
        if len(candidates) != 1 or not candidates[0].matches(mention):
            raise ExtractionError(
                f"Model amount or unit is not explicit for {mention.food}. "
                "Provide grams beside each food or a supported source measure."
            )
        amount = candidates[0]
        if any(amount.start < old.end and amount.end > old.start for old in used_amounts):
            raise ExtractionError("Model reused an amount. Provide grams beside each food.")
        used_amounts.append(amount)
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
        for preparation in (
            "raw",
            "roasted",
            "grilled",
            "stewed",
            "braised",
            "fried",
            "rotisserie",
        ):
            food = aliases.get(f"{preparation} chicken breast")
            if food is not None:
                aliases.setdefault(f"chicken breast {preparation}", food)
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


def assumed_raw_chicken(mention: Mention, catalog: Catalog, source_text: str | None) -> Food | None:
    target = _RAW_CHICKEN_DEFAULTS.get(normalize(mention.food))
    unit = UNIT_KEYS.get(mention.unit, mention.unit)
    if target is None or source_text is None or mention.quantity is None or unit not in MASS_GRAMS:
        return None
    mass_aliases = "|".join(
        re.escape(alias) for alias, key in UNIT_KEYS.items() if key in MASS_GRAMS
    )
    amount = rf"(?P<quantity>{QUANTITY_PATTERN})\s*(?P<unit>{mass_aliases})"
    food = r"(?P<food>chicken breasts?)"
    prefix = re.compile(rf"{amount}\s+(?:of\s+)?{food}")
    postfix = re.compile(rf"{food}\s*(?::|=)?\s*{amount}")
    other_prefix = re.compile(rf"{amount}\s+(?:of\s+)?(?P<food>.+)")
    other_postfix = re.compile(rf"(?P<food>.+?)\s*(?::|=)?\s*{amount}")
    candidates = []
    for clause in re.split(r"\band\b|\bplus\b|[,;\n]", source_text.casefold()):
        clause = normalize(clause).removeprefix("i ate ").rstrip(".! ")
        if not clause:
            continue
        if re.search(r"\bchicken breasts?\b", clause) is None:
            other = other_prefix.fullmatch(clause) or other_postfix.fullmatch(clause)
            if catalog.resolve(other["food"] if other else clause) is None:
                return None
            continue
        match = prefix.fullmatch(clause) or postfix.fullmatch(clause)
        if match is None:
            return None
        quantity = source_quantity(match["quantity"])
        source_unit = UNIT_KEYS[match["unit"]]
        candidates.append(
            quantity is not None
            and quantity * MASS_GRAMS[source_unit] == Fraction(mention.quantity) * MASS_GRAMS[unit]
        )
    return catalog.resolve(target) if any(candidates) else None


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
    mentions: tuple[Mention, ...],
    catalog: Catalog,
    raw: str | None = None,
    *,
    source_text: str | None = None,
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
            "assumption": None,
        }
        food = catalog.resolve(mention.food)
        if food is None:
            food = assumed_raw_chicken(mention, catalog, source_text)
            if food is not None:
                row["assumption"] = _RAW_CHICKEN_DISCLOSURE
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
