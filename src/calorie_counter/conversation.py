"""Session-local meal clarification with model-validated completed drafts."""

import re
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Literal

from calorie_counter.domain import (
    MASS_GRAMS,
    MAX_INPUT_LENGTH,
    UNIT_KEYS,
    InputError,
    Mention,
    calculate,
    decimal_text,
    normalize,
    validate_input,
)
from calorie_counter.service import MealService

PREPARATIONS = ("raw", "roasted", "grilled", "stewed", "braised", "fried", "rotisserie")
Field = Literal["food", "preparation", "amount", "unit", "target"]


@dataclass(frozen=True)
class Clarification:
    item: int
    field: Field
    candidates: tuple[int, ...] = ()
    correction: str = ""


@dataclass(frozen=True)
class ConversationState:
    draft: str = ""
    items: tuple[Mention, ...] = ()
    pending: Clarification | None = None
    last_target: int | None = None
    history: tuple[dict, ...] = ()
    result: dict | None = None
    model_result: dict | None = None


class ConversationController:
    def __init__(self, service: MealService):
        self.service = service

    def reset(self) -> ConversationState:
        return ConversationState()

    def edit(self, text: str, state: ConversationState | None = None) -> ConversationState:
        """An explicitly edited full draft starts a fresh extraction, keeping chat history."""
        state = state or self.reset()
        try:
            text = validate_input(text)
        except InputError as exc:
            return self._say(state, str(exc))
        state = replace(state, history=state.history + ({"role": "user", "content": text},))
        return self._extract(replace(state, items=(), pending=None, last_target=None), text)

    def send(self, message: str, state: ConversationState | None = None) -> ConversationState:
        state = state or self.reset()
        try:
            message = validate_input(message)
        except InputError as exc:
            return self._say(state, str(exc))
        reply = normalize(message).rstrip(".! ")
        if reply in {"new meal", "start over"}:
            return self.reset()
        state = replace(state, history=state.history + ({"role": "user", "content": message},))
        replacement = re.fullmatch(
            r"(?:replace (?:my |the )?meal with|my meal is)\s+(.+)",
            message,
            re.IGNORECASE | re.DOTALL,
        )
        if replacement:
            return self._extract(
                replace(state, items=(), pending=None, last_target=None), replacement[1].strip()
            )
        if not state.draft:
            return self._extract(state, message)
        if reply in {"retry", "try again"}:
            return self._extract(state, state.draft, expected=state.items or None)
        correction = re.sub(r"^(?:actually[, ]*|change |make |set )", "", reply)
        description = self._description(
            re.sub(r"^(?:actually[, ]*|change |make |set )", "", message, flags=re.IGNORECASE)
        )
        targets = self._targets(correction, state)
        if description and (description > 1 or not targets):
            return self._extract(replace(state, items=(), pending=None, last_target=None), message)
        if not state.items:
            return self._say(state, "Send a corrected full meal description in Message, or retry.")
        if state.pending and state.pending.field == "target":
            pending = state.pending
            targets = self._targets(reply, state, pending.candidates)
            if len(targets) != 1:
                return self._say(state, self._question(state))
            return self._correct(replace(state, pending=None), pending.correction, targets[0])
        if state.pending:
            if (
                correction == reply
                and state.pending.field in {"food", "preparation"}
                and self._replacement_food(state.items[state.pending.item], reply)
            ):
                return self._answer(state, reply, state.pending)
            # A named correction can interrupt a question about a different food.
            # Bare quantities still answer the pending question, even after "Actually".
            targets = (
                []
                if self._amount(correction, state.items[state.pending.item])
                else self._targets(correction, state)
            )
            if not targets and correction != reply and correction in PREPARATIONS:
                targets = [
                    i
                    for i, item in enumerate(state.items)
                    if self.service.catalog.resolve(item.food)
                    and self._replacement_food(item, correction)
                ]
                if state.last_target in targets:
                    targets = [state.last_target]
            if len(targets) == 1:
                return self._correct(state, correction, targets[0])
            if targets:
                state = replace(
                    state, pending=Clarification(0, "target", tuple(targets), correction)
                )
                return self._say(state, self._question(state))
            if re.search(r"\bitem\s+\d+\b", correction):
                return self._say(
                    state,
                    "Choose an existing item number or send the full revised meal in Message.",
                )
            return self._answer(state, reply, state.pending)
        targets = self._targets(correction, state)
        if len(targets) == 1:
            return self._correct(state, correction, targets[0])
        if not targets and re.search(r"\bitem\s+\d+\b", correction):
            return self._say(
                state, "Choose an existing item number or send the full revised meal in Message."
            )
        if not targets and state.last_target is not None:
            return self._correct(state, correction, state.last_target)
        if not targets and len(state.items) == 1:
            return self._correct(state, correction, 0)
        candidates = tuple(targets or range(len(state.items)))
        state = replace(state, pending=Clarification(0, "target", candidates, correction))
        return self._say(state, self._question(state))

    def _description(self, reply: str) -> int:
        units = set(UNIT_KEYS)
        units.update(unit for food in self.service.catalog.foods for unit in food.portions)
        unit_pattern = "|".join(re.escape(unit) for unit in sorted(units, key=len, reverse=True))
        clauses = [
            normalize(clause).rstrip(".! ")
            for clause in re.split(r"\s*(?:\band\b|[,;\n])\s*", reply, flags=re.IGNORECASE)
        ]
        for clause in clauses:
            match = re.fullmatch(rf"(?:\d+(?:\.\d+)?|\.\d+)\s*(?:{unit_pattern})\s+(.+)", clause)
            if match is None:
                food = re.sub(r"^(?:some |a piece of )", "", clause)
                if len(clauses) > 1 and self.service.catalog.resolve(food):
                    continue
                return 0
            if set(match[1].split()) <= {*PREPARATIONS, "cooked", "to", "is", "was", "at"}:
                return 0
        return len(clauses)

    def _extract(
        self, state: ConversationState, text: str, expected: tuple[Mention, ...] | None = None
    ) -> ConversationState:
        extraction = self.service.extract(text)
        state = replace(state, model_result=extraction)
        if extraction["status"] != "ok":
            # Retain usable confirmed fields and the exact submitted draft on model failures.
            draft = text if isinstance(text, str) and len(text) <= MAX_INPUT_LENGTH else state.draft
            return self._say(
                replace(state, draft=draft, result=extraction),
                extraction["message"] + " Send the corrected full meal in Message, or retry.",
            )
        items = tuple(
            Mention(
                row["food"],
                None if row["quantity"] is None else Decimal(row["quantity"]),
                row["unit"],
            )
            for row in extraction["items"]
        )
        if expected is not None and not self._same_items(expected, items):
            result = extraction | {
                "status": "model_error",
                "message": "The model changed or omitted confirmed meal details. Please retry.",
                "total_kcal": None,
            }
            return self._say(replace(state, draft=text, result=result), result["message"])
        items = expected if expected is not None else items
        result = calculate(items, self.service.catalog, extraction["raw_output"]).as_dict()
        result["metrics"] = extraction.get("metrics")
        state = replace(state, draft=text, items=items, pending=None, result=result)
        pending = self._next(items)
        if pending:
            return self._say(
                replace(state, pending=pending), self._question(replace(state, pending=pending))
            )
        if not items:
            return self._say(state, 'No foods were identified. Try "100 g banana" in Message.')
        return self._say(
            state,
            f"Estimated total: {result['total_kcal']} kcal. "
            "Review the current meal; send a correction or full revised meal in Message.",
        )

    def _same_items(self, expected: tuple[Mention, ...], actual: tuple[Mention, ...]) -> bool:
        def key(item):
            food = self.service.catalog.resolve(item.food)
            unit = UNIT_KEYS.get(item.unit, item.unit)
            amount = item.quantity
            if unit in MASS_GRAMS and amount is not None:
                amount *= MASS_GRAMS[unit]
                unit = "g"
            return (food.fdc_id if food else normalize(item.food), amount, unit)

        return sorted(map(key, expected), key=str) == sorted(map(key, actual), key=str)

    def _next(self, items: tuple[Mention, ...]) -> Clarification | None:
        for index, item in enumerate(items):
            food = self.service.catalog.resolve(item.food)
            if food is None:
                field = "preparation" if self._chicken(item.food) else "food"
                return Clarification(index, field)
            if item.quantity is None:
                return Clarification(index, "amount")
            if item.unit not in food.portions and UNIT_KEYS.get(item.unit) not in MASS_GRAMS:
                return Clarification(index, "unit")
        return None

    @staticmethod
    def _chicken(food: str) -> bool:
        return "chicken breast" in normalize(food)

    def _question(self, state: ConversationState) -> str:
        pending = state.pending
        if pending.field == "target":
            choices = "; ".join(
                f"{i + 1}: "
                + " ".join(
                    str(v)
                    for v in (
                        decimal_text(state.items[i].quantity),
                        state.items[i].unit,
                        state.items[i].food,
                    )
                    if v is not None
                )
                for i in pending.candidates
            )
            return f"Which food should change? Reply with its number: {choices}."
        item = state.items[pending.item]
        label = f"item {pending.item + 1} ({item.food})"
        if pending.field == "preparation":
            return (
                f"How was {label} prepared? Choose {', '.join(PREPARATIONS)}. "
                "Chicken entries cover meat only, without skin, breading or sauces."
            )
        if pending.field == "food":
            choices = self._food_suggestions(item.food)
            return f"Which supported food and preparation should replace {label}? " + (
                "Choose an exact listed identity: " + "; ".join(choices) + "."
                if choices
                else "Try banana, cooked white rice, dry oats, or grilled chicken breast."
            )
        if pending.field == "amount":
            return (
                f"How much {label}? Give a positive amount, "
                "preferably with grams (for example 100 g)."
            )
        food = self.service.catalog.resolve(item.food)
        choices = ", ".join(dict.fromkeys(("g", "kg", *food.portions)))
        return f"Which unit for {label}? Supported choices: {choices}."

    def _food_suggestions(self, unresolved: str) -> tuple[str, ...]:
        """Offer catalog choices sharing an explicit food word; never resolve by similarity."""
        modifiers = {
            "raw",
            "cooked",
            "grilled",
            "roasted",
            "boiled",
            "fried",
            "baked",
            "dry",
            "with",
            "without",
            "and",
            "only",
            "lean",
            "fat",
            "salt",
            "boneless",
            "skin",
            "meat",
            "plain",
            "fresh",
            "whole",
            "breast",
            "of",
            "the",
            "in",
            "sauce",
        }
        words = set(re.findall(r"[a-z]+", normalize(unresolved))) - modifiers
        candidates = [
            food
            for food in self.service.catalog.foods
            if words.intersection(re.findall(r"[a-z]+", normalize(food.name)))
        ]
        candidates.sort(key=lambda food: ("ground" in normalize(food.name), food.name))
        return tuple(
            min(
                (
                    alias
                    for alias, matched in self.service.catalog.aliases.items()
                    if matched is food
                ),
                key=len,
            )
            for food in candidates[:6]
        )

    def _answer(self, state: ConversationState, reply: str, pending: Clarification):
        reply = re.sub(r"^actually[, ]*", "", reply)
        item = state.items[pending.item]
        if pending.field in {"food", "preparation"}:
            food = self._replacement_food(item, reply)
            if food is None:
                return self._say(
                    state, "That food or preparation is not supported. " + self._question(state)
                )
            updated = replace(item, food=food)
        elif pending.field == "amount":
            amount = self._amount(reply, item)
            if amount is None:
                return self._say(
                    state,
                    "Use a positive amount from 0.000001 to 1000000 with a supported unit. "
                    "For a full meal edit, send the full revised meal in Message. "
                    + self._question(state),
                )
            updated = replace(item, quantity=amount[0], unit=amount[1] or item.unit)
        else:
            food = self.service.catalog.resolve(item.food)
            unit = UNIT_KEYS.get(reply, reply)
            if unit not in MASS_GRAMS and reply not in food.portions:
                return self._say(state, "That unit is not supported. " + self._question(state))
            updated = replace(item, unit=unit if unit in MASS_GRAMS else reply)
        return self._update(state, pending.item, updated)

    def _replacement_food(self, item: Mention, reply: str) -> str | None:
        if self.service.catalog.resolve(reply):
            return reply
        if self._chicken(item.food) and reply in PREPARATIONS:
            candidate = f"{reply} chicken breast"
            if self.service.catalog.resolve(candidate):
                return candidate
        return None

    def _amount(self, reply: str, item: Mention) -> tuple[Decimal, str | None] | None:
        match = re.fullmatch(r"(\d+(?:\.\d+)?|\.\d+)(?:\s*([a-z][a-z ]*))?", reply)
        if match is None:
            return None
        amount = Decimal(match[1])
        if not Decimal("0.000001") <= amount <= Decimal("1000000"):
            return None
        unit = UNIT_KEYS.get(match[2], match[2])
        food = self.service.catalog.resolve(item.food)
        if (
            unit is not None
            and unit not in MASS_GRAMS
            and (food is None or unit not in food.portions)
        ):
            return None
        return amount, unit

    def _targets(self, reply: str, state: ConversationState, candidates=None) -> list[int]:
        candidates = range(len(state.items)) if candidates is None else candidates
        number = re.fullmatch(r"(?:item\s+)?(\d+)", reply)
        explicit = re.search(r"\bitem\s+(\d+)\b", reply)
        if number or explicit:
            index = int((number or explicit)[1]) - 1
            return [index] if index in candidates else []
        exact = [
            i
            for i in candidates
            if re.search(r"(?<!\w)" + re.escape(normalize(state.items[i].food)) + r"(?!\w)", reply)
        ]
        if exact:
            return exact
        targets = []
        for i in candidates:
            item = state.items[i]
            aliases = [normalize(item.food)]
            if self._chicken(item.food):
                aliases.append("chicken breast")
            if any(re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", reply) for a in aliases):
                targets.append(i)
        return targets

    def _correct(self, state: ConversationState, reply: str, target: int) -> ConversationState:
        item = state.items[target]
        reply = re.sub(r"^(?:actually[, ]*|change |make |set )", "", reply)
        reply = re.sub(r"\bitem\s+\d+\b", "", reply).strip()
        # A complete replacement is an exact amount, supported unit and catalog food.
        words = reply.split()
        for split in range(1, len(words)):
            food = " ".join(words[split:])
            if self.service.catalog.resolve(food) is None:
                continue
            replacement = replace(item, food=food)
            amount = self._amount(" ".join(words[:split]), replacement)
            if amount is not None and amount[1] is not None:
                return self._update(
                    state, target, replace(replacement, quantity=amount[0], unit=amount[1])
                )
        # Restrict corrections to one explicit supported value and a clear existing target.
        value = reply
        for label in sorted(
            {
                normalize(item.food),
                "chicken breast" if self._chicken(item.food) else normalize(item.food),
            },
            key=len,
            reverse=True,
        ):
            value = re.sub(r"(?<!\w)" + re.escape(label) + r"(?!\w)", "", value)
        value = re.sub(r"^(?:to|is|was|at)\s+", "", value.strip()).strip()
        food = self._replacement_food(item, reply) or self._replacement_food(item, value)
        if food is not None:
            return self._update(state, target, replace(item, food=food))
        amount = self._amount(value, item)
        if amount is not None:
            return self._update(
                state, target, replace(item, quantity=amount[0], unit=amount[1] or item.unit)
            )
        return self._say(
            state,
            "I could not apply that correction. Give a supported preparation "
            "or positive amount with a supported unit and name the food. "
            "For a full meal edit, send the full revised meal in Message.",
        )

    def _update(self, state: ConversationState, index: int, item: Mention) -> ConversationState:
        items = state.items[:index] + (item,) + state.items[index + 1 :]
        draft = " and ".join(
            " ".join(str(v) for v in (decimal_text(i.quantity), i.unit, i.food) if v is not None)
            for i in items
        )
        if len(draft) > MAX_INPUT_LENGTH:
            return self._say(state, f"The updated meal exceeds {MAX_INPUT_LENGTH} characters.")
        state = replace(state, draft=draft, items=items, pending=None, last_target=index)
        pending = self._next(items)
        if pending:
            # Partial drafts are visibly incomplete; do not retain an obsolete estimate.
            result = calculate(items, self.service.catalog).as_dict()
            state = replace(state, pending=pending, result=result)
            return self._say(state, self._question(state))
        return self._extract(state, draft, expected=items)

    @staticmethod
    def _say(state: ConversationState, text: str) -> ConversationState:
        return replace(state, history=state.history + ({"role": "assistant", "content": text},))
