import json
from dataclasses import asdict

import pytest

from calorie_counter.conversation import ConversationController
from calorie_counter.runtime import Generation
from calorie_counter.service import MealService


def raw(*items):
    return json.dumps({"items": [dict(food=f, quantity=q, unit=u) for f, q, u in items]})


class ScriptedModel:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.inputs = []

    def generate(self, text):
        self.inputs.append(text)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return Generation(response, 0.25, 0.5, 123, 456)


def controller(*responses):
    model = ScriptedModel(*responses)
    return ConversationController(MealService(model)), model


def test_chicken_follow_up_and_correction_preserve_amount_and_model_validation():
    c, model = controller(
        raw(("chicken breast", 500, "g")),
        raw(("roasted chicken breast", 500, "g")),
        raw(("grilled chicken breast", 500, "g")),
    )
    start = c.send("500 g chicken breast")
    assert start.pending.field == "preparation"
    assert start.result["total_kcal"] is None
    assert "raw, roasted, grilled" in start.history[-1]["content"]
    roasted = c.send("roasted", start)
    assert roasted.draft == "500 g roasted chicken breast"
    assert roasted.result["total_kcal"] == "825.0"
    grilled = c.send("Actually, grilled", roasted)
    assert grilled.draft == "500 g grilled chicken breast"
    assert grilled.result["total_kcal"] == "755.0"
    assert model.inputs == ["500 g chicken breast", roasted.draft, grilled.draft]
    assert start.draft == "500 g chicken breast"


def test_multiple_foods_sequential_questions_and_preservation():
    c, model = controller(
        raw(
            ("cooked white rice", 150, "g"), ("chicken breast", 500, "g"), ("dry oats", None, None)
        ),
        raw(
            ("cooked white rice", 150, "g"),
            ("roasted chicken breast", 500, "g"),
            ("dry oats", 30, "g"),
        ),
    )
    state = c.send("150 g cooked white rice and 500 g chicken breast and dry oats")
    state = c.send("roasted", state)
    assert state.pending.field == "amount" and state.pending.item == 2
    assert "How much" in state.history[-1]["content"]
    assert len(model.inputs) == 1
    state = c.send("30 g", state)
    assert state.result["status"] == "complete"
    assert state.result["items"][0]["kcal"] == "195.0"
    assert "150 g cooked white rice and 500 g roasted chicken breast" in state.draft


@pytest.mark.parametrize(
    "reply", ["Actually, grilled", "chicken breast to grilled", "item 2 to grilled"]
)
def test_correction_interrupts_another_food_question_and_preserves_pending(reply):
    c, model = controller(
        raw(("banana", 100, "g"), ("chicken breast", 500, "g"), ("dry oats", None, None)),
        raw(("banana", 100, "g"), ("grilled chicken breast", 500, "g"), ("dry oats", 30, "g")),
    )
    state = c.send("100 g banana and 500 g chicken breast and dry oats")
    state = c.send("roasted", state)
    corrected = c.send(reply, state)
    assert corrected.draft == "100 g banana and 500 g grilled chicken breast and dry oats"
    assert corrected.items[0] == state.items[0]
    assert corrected.items[1].quantity == state.items[1].quantity
    assert corrected.items[2] == state.items[2]
    assert corrected.pending == state.pending
    assert "How much item 3 (dry oats)" in corrected.history[-1]["content"]
    assert len(model.inputs) == 1
    completed = c.send("30 g", corrected)
    assert completed.result["status"] == "complete"
    assert model.inputs[-1] == completed.draft


@pytest.mark.parametrize("reply", ["30 g", "Actually, 30 g", "2", "Actually, 2"])
def test_quantity_reply_stays_with_pending_food_after_preparation(reply):
    amount = 2 if reply.endswith("2") else 30
    unit = None if amount == 2 else "g"
    responses = [raw(("chicken breast", 500, "g"), ("dry oats", None, None))]
    if unit:
        responses.append(raw(("roasted chicken breast", 500, "g"), ("dry oats", amount, unit)))
    c, _ = controller(*responses)
    state = c.send("500 g chicken breast and dry oats")
    state = c.send("roasted", state)
    after = c.send(reply, state)
    assert after.items[0] == state.items[0]
    assert after.items[1].quantity == amount
    assert after.items[1].unit == unit
    assert (after.pending.field if after.pending else None) == ("unit" if unit is None else None)


@pytest.mark.parametrize("reply", ["Actually, grilled", "chicken breast to grilled"])
def test_ambiguous_correction_interrupts_pending_question_without_losing_details(reply):
    c, model = controller(
        raw(
            ("roasted chicken breast", 100, "g"),
            ("roasted chicken breast", 500, "g"),
            ("dry oats", None, None),
        )
    )
    state = c.send("100 g roasted chicken breast and 500 g roasted chicken breast and dry oats")
    ambiguous = c.send(reply, state)
    assert ambiguous.items == state.items and ambiguous.draft == state.draft
    assert ambiguous.pending.field == "target"
    assert ambiguous.pending.candidates == (0, 1)
    assert "1: 100 g roasted chicken breast" in ambiguous.history[-1]["content"]
    corrected = c.send("2", ambiguous)
    assert corrected.items[0] == state.items[0] and corrected.items[2] == state.items[2]
    assert corrected.items[1].food == "grilled chicken breast"
    assert corrected.items[1].quantity == 500
    assert corrected.pending == state.pending
    assert "How much item 3 (dry oats)" in corrected.history[-1]["content"]
    assert len(model.inputs) == 1


def test_rice_chicken_total_and_targeted_later_amount_correction():
    c, _ = controller(
        raw(("cooked white rice", 150, "g"), ("chicken breast", 500, "g")),
        raw(("cooked white rice", 150, "g"), ("roasted chicken breast", 500, "g")),
        raw(("cooked white rice", 150, "g"), ("roasted chicken breast", 250, "g")),
    )
    state = c.send("150 g cooked white rice and 500 g chicken breast")
    state = c.send("roasted", state)
    assert state.result["total_kcal"] == "1020.0"
    state = c.send("chicken breast to 250 g", state)
    assert state.draft == "150 g cooked white rice and 250 g roasted chicken breast"
    assert state.result["items"][0]["kcal"] == "195.0"


@pytest.mark.parametrize("reply", ["0 g", "-10 g", "nan", "1000001 g", "lots", "1e4 g"])
def test_invalid_amount_retains_draft_and_pending(reply):
    c, model = controller(raw(("dry oats", None, None)))
    state = c.send("dry oats")
    after = c.send(reply, state)
    assert after.draft == state.draft and after.items == state.items
    assert after.pending == state.pending
    assert "positive amount" in after.history[-1]["content"]
    assert len(model.inputs) == 1


def test_missing_unit_and_unsupported_unit():
    c, _ = controller(raw(("banana", None, None)), raw(("banana", 100, "g")))
    state = c.send("banana")
    state = c.send("100", state)
    assert state.pending.field == "unit"
    bad = c.send("bucket", state)
    assert bad.draft == state.draft and bad.pending == state.pending
    state = c.send("grams", bad)
    assert state.result["total_kcal"] == "89.0"


def test_unknown_preparation_and_repeated_reply_remain_focused():
    c, model = controller(
        raw(("cooked chicken breast", 500, "g")),
        raw(("roasted chicken breast", 500, "g")),
        raw(("roasted chicken breast", 500, "g")),
    )
    state = c.send("500 g cooked chicken breast")
    for reply in ["air fried", "maybe", "roasted and grilled"]:
        after = c.send(reply, state)
        assert after.draft == state.draft and after.pending == state.pending
        assert "not supported" in after.history[-1]["content"]
        state = after
    state = c.send("roasted", state)
    repeated = c.send("roasted", state)
    assert repeated.draft == state.draft
    assert repeated.result["total_kcal"] == "825.0"
    assert len(model.inputs) == 3


def test_unknown_food_requires_supported_replacement():
    c, _ = controller(raw(("mystery stew", 100, "g")), raw(("banana", 100, "g")))
    state = c.send("100 g mystery stew")
    assert state.pending.field == "food"
    assert (
        "Try banana, cooked white rice, dry oats, or grilled chicken breast"
        in (state.history[-1]["content"])
    )
    invalid = c.send("magic soup", state)
    assert invalid.items == state.items
    state = c.send("banana", invalid)
    assert state.draft == "100 g banana" and state.result["total_kcal"] == "89.0"


@pytest.mark.parametrize(
    "unresolved,replacement,total",
    [
        ("mystery stew", "banana", "178.0"),
        ("chicken breast", "roasted chicken breast", "330.0"),
    ],
)
def test_pending_food_answer_can_match_an_existing_food(unresolved, replacement, total):
    c, model = controller(
        raw((unresolved, 100, "g"), (replacement, 100, "g")),
        raw((replacement, 100, "g"), (replacement, 100, "g")),
    )
    state = c.send(f"100 g {unresolved} and 100 g {replacement}")
    completed = c.send(replacement, state)
    assert completed.pending is None
    assert completed.draft == f"100 g {replacement} and 100 g {replacement}"
    assert completed.items[1] == state.items[1]
    assert completed.result["status"] == "complete"
    assert completed.result["total_kcal"] == total
    assert model.inputs[-1] == completed.draft


def test_two_similar_foods_require_explicit_target():
    c, model = controller(
        raw(("roasted chicken breast", 100, "g"), ("grilled chicken breast", 200, "g")),
        raw(("roasted chicken breast", 100, "g"), ("fried chicken breast", 200, "g")),
    )
    state = c.send("100 g roasted chicken breast and 200 g grilled chicken breast")
    ambiguous = c.send("chicken breast to fried", state)
    assert ambiguous.pending.field == "target" and ambiguous.draft == state.draft
    assert len(model.inputs) == 1
    unclear = c.send("chicken breast", ambiguous)
    assert unclear.pending == ambiguous.pending
    state = c.send("2", unclear)
    assert state.draft == "100 g roasted chicken breast and 200 g fried chicken breast"


def test_model_failure_keeps_confirmed_draft_and_supports_retry_and_edit():
    c, model = controller(
        raw(("chicken breast", 500, "g")),
        "broken output",
        raw(("roasted chicken breast", 500, "g")),
        raw(("banana", 100, "g")),
    )
    state = c.send("500 g chicken breast")
    failed = c.send("roasted", state)
    assert failed.draft == "500 g roasted chicken breast"
    assert failed.result["status"] == "model_error"
    assert failed.result["raw_output"] == "broken output"
    state = c.send("retry", failed)
    assert state.result["total_kcal"] == "825.0"
    state = c.edit("100 g banana", state)
    assert state.draft == "100 g banana" and state.result["total_kcal"] == "89.0"
    assert model.inputs[-1] == "100 g banana"


@pytest.mark.parametrize(
    "response",
    [
        raw(("roasted chicken breast", 500, "g")),
        raw(("banana", 100, "g"), ("roasted chicken breast", None, None)),
    ],
)
def test_model_cannot_omit_or_change_confirmed_foods(response):
    c, _ = controller(raw(("banana", 100, "g"), ("chicken breast", 500, "g")), response)
    state = c.send("100 g banana and 500 g chicken breast")
    state = c.send("roasted", state)
    assert state.result["status"] == "model_error"
    assert "changed or omitted" in state.result["message"]
    assert state.draft == "100 g banana and 500 g roasted chicken breast"
    assert len(state.items) == 2
    assert state.result["raw_output"] == response


def test_initial_failure_never_parses_foods_and_user_can_retry_or_edit():
    c, _ = controller(RuntimeError("offline"), raw(("banana", 100, "g")))
    failed = c.send("100 g banana")
    assert failed.items == () and failed.result["status"] == "model_error"
    assert failed.draft == "100 g banana"
    bad = c.send("grilled", failed)
    assert bad.items == () and "retry" in bad.history[-1]["content"]
    assert c.send("retry", bad).result["total_kcal"] == "89.0"


def test_reset_and_independent_states_and_input_caps():
    c, model = controller(raw(("chicken breast", 500, "g")), raw(("banana", 100, "g")))
    first = c.send("500 g chicken breast")
    second = c.send("100 g banana")
    assert first.pending.field == "preparation" and second.pending is None
    reset = c.reset()
    assert asdict(reset) == dict(
        draft="",
        items=(),
        pending=None,
        last_target=None,
        history=(),
        result=None,
        model_result=None,
    )
    assert c.send("x" * 1201, first).draft == first.draft
    assert c.send(" ", first).items == first.items
    assert len(model.inputs) == 2


def test_direct_legacy_api_retains_raw_assumption():
    c, _ = controller(raw(("chicken breast", 500, "g")))
    result = c.service.analyze("500 g chicken breast")
    assert result["total_kcal"] == "600.0"
    assert result["items"][0]["assumption"]


def test_item_cap_is_a_model_error_without_fabricated_draft_items():
    response = raw(*[("banana", 100, "g")] * 21)
    c, _ = controller(response)
    state = c.send(" and ".join(["100 g banana"] * 21))
    assert state.result["status"] == "model_error"
    assert "20" in state.result["message"]
    assert state.result["raw_output"] == response
    assert state.items == ()


def test_invalid_target_and_zero_correction_preserve_completed_draft():
    c, model = controller(raw(("roasted chicken breast", 500, "g")))
    state = c.send("500 g roasted chicken breast")
    for reply in ["item 99 to 100 g", "0 g", "-50 g", "air fried"]:
        after = c.send(reply, state)
        assert after.draft == state.draft and after.items == state.items
        assert after.result == state.result
    assert len(model.inputs) == 1


def test_validation_reordering_does_not_change_correction_target():
    c, _ = controller(
        raw(("banana", 100, "g"), ("chicken breast", 500, "g")),
        raw(("roasted chicken breast", 500, "g"), ("banana", 100, "g")),
        raw(("banana", 100, "g"), ("grilled chicken breast", 500, "g")),
    )
    state = c.send("100 g banana and 500 g chicken breast")
    state = c.send("roasted", state)
    state = c.send("Actually, grilled", state)
    assert state.draft == "100 g banana and 500 g grilled chicken breast"
    assert state.result["items"][0]["food"] == "banana"


def test_edit_input_error_keeps_usable_confirmed_draft():
    c, _ = controller(raw(("banana", 100, "g")))
    state = c.send("100 g banana")
    for text in ["", "x" * 1201]:
        after = c.edit(text, state)
        assert after.items == state.items and after.draft == state.draft


def test_compact_amount_reply_and_later_correction():
    c, _ = controller(
        raw(("banana", None, None)), raw(("banana", 100, "g")), raw(("banana", 200, "g"))
    )
    state = c.send("banana")
    state = c.send("100g", state)
    assert state.draft == "100 g banana" and state.result["total_kcal"] == "89.0"
    state = c.send("200g", state)
    assert state.draft == "200 g banana" and state.result["total_kcal"] == "178.0"


def test_ambiguous_target_question_distinguishes_identical_foods_by_amount():
    c, _ = controller(
        raw(("roasted chicken breast", 100, "g"), ("roasted chicken breast", 200, "g"))
    )
    state = c.send("100 g roasted chicken breast and 200 g roasted chicken breast")
    state = c.send("Actually, grilled", state)
    question = state.history[-1]["content"]
    assert "1: 100 g roasted chicken breast" in question
    assert "2: 200 g roasted chicken breast" in question


@pytest.mark.parametrize("reply", ["500 g raw chicken breast", "500 grams raw chicken breast"])
def test_explicit_food_amount_replacement_revalidates_without_corrupting_unit(reply):
    c, model = controller(
        raw(("roasted chicken breast", 500, "g")),
        raw(("raw chicken breast", 500, "g")),
    )
    state = c.send("500 g roasted chicken breast")
    corrected = c.send(reply, state)
    assert corrected.draft == "500 g raw chicken breast"
    assert corrected.pending is None
    assert corrected.result["total_kcal"] == "600.0"
    assert model.inputs == [state.draft, corrected.draft]


def test_explicit_food_amount_replacement_preserves_other_pending_food():
    c, model = controller(
        raw(("roasted chicken breast", 500, "g"), ("dry oats", None, None)),
        raw(("raw chicken breast", 500, "g"), ("dry oats", 30, "g")),
    )
    state = c.send("500 g roasted chicken breast and dry oats")
    corrected = c.send("500 g raw chicken breast", state)
    assert corrected.draft == "500 g raw chicken breast and dry oats"
    assert corrected.pending == state.pending
    assert corrected.items[1] == state.items[1]
    completed = c.send("30 g", corrected)
    assert completed.result["status"] == "complete"
    assert model.inputs == [state.draft, completed.draft]


@pytest.mark.parametrize(
    "reply", ["250 g raw", "250 bucket", "250 cup", "250 g raw chicken breast please"]
)
def test_malformed_amount_correction_keeps_completed_draft_and_explains_edit(reply):
    c, model = controller(raw(("roasted chicken breast", 500, "g")))
    state = c.send("500 g roasted chicken breast")
    rejected = c.send(reply, state)
    assert rejected.draft == state.draft and rejected.items == state.items
    assert rejected.pending == state.pending and rejected.result == state.result
    assert "full revised meal in Message" in rejected.history[-1]["content"]
    assert len(model.inputs) == 1


@pytest.mark.parametrize("reply", ["250 g raw", "250 bucket", "250 cup"])
def test_malformed_amount_answer_retains_pending_question_and_allows_valid_answer(reply):
    c, model = controller(
        raw(("raw chicken breast", None, None)), raw(("raw chicken breast", 250, "g"))
    )
    state = c.send("raw chicken breast")
    rejected = c.send(reply, state)
    assert rejected.draft == state.draft and rejected.items == state.items
    assert rejected.pending == state.pending
    assert "full revised meal in Message" in rejected.history[-1]["content"]
    completed = c.send("250 g", rejected)
    assert completed.draft == "250 g raw chicken breast"
    assert completed.result["total_kcal"] == "300.0"
    assert len(model.inputs) == 2


def test_rejected_amount_correction_can_be_followed_by_preparation_answer():
    c, model = controller(
        raw(("roasted chicken breast", 500, "g")), raw(("raw chicken breast", 500, "g"))
    )
    state = c.send("500 g roasted chicken breast")
    rejected = c.send("500 g raw", state)
    corrected = c.send("raw", rejected)
    assert corrected.draft == "500 g raw chicken breast"
    assert corrected.pending is None
    assert corrected.result["total_kcal"] == "600.0"
    assert len(model.inputs) == 2


def test_amount_corrections_accept_food_specific_multiword_portions_and_missing_unit():
    c, _ = controller(
        raw(("banana", None, None)),
        raw(("banana", 2, "extra small")),
        raw(("banana", 3, "extra small")),
    )
    state = c.send("banana")
    portion = c.send("2 extra small", state)
    assert portion.pending is None
    assert portion.draft == "2 extra small banana"
    assert portion.result["total_kcal"] == "144.2"
    corrected = c.send("3", portion)
    assert corrected.draft == "3 extra small banana"
    assert corrected.result["total_kcal"] == "216.3"


def test_message_full_revised_meal_replaces_original_through_model():
    c, model = controller(
        raw(("roasted chicken breast", 100, "g")),
        raw(("cooked white rice", 150, "g"), ("grilled chicken breast", 200, "g")),
    )
    original = c.send("100 g roasted chicken breast")
    description = "150 g cooked white rice and 200 g grilled chicken breast"
    revised = c.send(description, original)
    assert revised.draft == description
    assert revised.result["total_kcal"] == "497.0"
    assert model.inputs == [original.draft, description]


def test_full_revised_meal_can_introduce_unsupported_food_and_keep_latest_draft():
    description = "100 g mystery stew and 200 g chicken breast"
    c, model = controller(
        raw(("banana", 100, "g")),
        raw(("mystery stew", 100, "g"), ("chicken breast", 200, "g")),
        raw(("banana", 100, "g"), ("grilled chicken breast", 200, "g")),
    )
    revised = c.send(description, c.send("100 g banana"))
    assert revised.draft == description
    assert revised.pending.field == "food"
    revised = c.send("banana", revised)
    assert revised.draft == "100 g banana and 200 g chicken breast"
    assert revised.pending.field == "preparation"
    completed = c.send("grilled", revised)
    assert completed.result["total_kcal"] == "391.0"
    assert model.inputs == ["100 g banana", description, completed.draft]


def test_message_corrected_description_after_initial_failure():
    c, model = controller(RuntimeError("offline"), raw(("banana", 100, "g")))
    failed = c.send("100 g chicken breast")
    corrected = c.send("100 g banana", failed)
    assert corrected.draft == "100 g banana"
    assert corrected.result["total_kcal"] == "89.0"
    assert model.inputs == ["100 g chicken breast", "100 g banana"]


def test_full_revised_description_failure_retry_cannot_restore_old_meal():
    description = "150 g cooked white rice and 200 g grilled chicken breast"
    c, model = controller(
        raw(("banana", 100, "g")),
        "broken output",
        raw(("cooked white rice", 150, "g"), ("grilled chicken breast", 200, "g")),
    )
    failed = c.send(description, c.send("100 g banana"))
    assert failed.draft == description and failed.items == ()
    assert failed.pending is None and failed.last_target is None
    assert failed.result["status"] == "model_error"
    completed = c.send("retry", failed)
    assert completed.draft == description
    assert completed.result["total_kcal"] == "497.0"
    assert model.inputs == ["100 g banana", description, description]


@pytest.mark.parametrize("command", ["new meal", "start over", "New meal!"])
@pytest.mark.parametrize("food", ["chicken breast", "grilled chicken breast"])
def test_removed_reset_words_do_not_forget_the_meal(command, food):
    c, model = controller(raw((food, 500, "g")), raw(("grilled chicken breast", 500, "g")))
    original = c.send(f"500 g {food}")
    retained = c.send(command, original)
    assert retained.draft == original.draft
    assert retained.items == original.items
    assert retained.pending == original.pending
    assert retained.result == original.result
    assert retained.history[: len(original.history)] == original.history
    completed = c.send("grilled", retained)
    assert completed.result["total_kcal"] == "755.0"
    assert len(model.inputs) == 2


@pytest.mark.parametrize(
    "description",
    [
        "Actually, 150 g cooked white rice and 200 g grilled chicken breast",
        "150 grams cooked white rice, 200 grams grilled chicken breast",
        "150 g cooked white rice; 200 g grilled chicken breast",
    ],
)
def test_full_revised_description_delimiters_and_correction_prefix(description):
    c, model = controller(
        raw(("banana", 100, "g")),
        raw(("cooked white rice", 150, "g"), ("grilled chicken breast", 200, "g")),
    )
    revised = c.send(description, c.send("100 g banana"))
    assert revised.draft == description
    assert revised.result["total_kcal"] == "497.0"
    assert model.inputs[-1] == description


def test_full_revised_description_with_missing_amount_asks_about_latest_food():
    c, model = controller(
        raw(("banana", 100, "g")),
        raw(("cooked white rice", 150, "g"), ("dry oats", None, None)),
        raw(("cooked white rice", 150, "g"), ("dry oats", 30, "g")),
    )
    description = "150 g cooked white rice and some dry oats"
    revised = c.send(description, c.send("100 g banana"))
    assert revised.draft == description and revised.pending.item == 1
    assert revised.pending.field == "amount"
    completed = c.send("30 g", revised)
    assert completed.draft == "150 g cooked white rice and 30 g dry oats"
    assert completed.result["status"] == "complete"
    assert "banana" not in completed.draft
    assert model.inputs == ["100 g banana", description, completed.draft]


@pytest.mark.parametrize("fails_first", [False, True])
def test_multiline_revision_replaces_same_foods_and_retries_latest_draft(fails_first):
    original = "100 g cooked white rice and 100 g grilled chicken breast"
    description = "150 g cooked white rice\n200 g grilled chicken breast"
    replacement = raw(("cooked white rice", 150, "g"), ("grilled chicken breast", 200, "g"))
    responses = [raw(("cooked white rice", 100, "g"), ("grilled chicken breast", 100, "g"))]
    if fails_first:
        responses.append("broken output")
    c, model = controller(*responses, replacement)
    state = c.send(original)
    revised = c.send(description, state)
    assert revised.draft == description
    if fails_first:
        assert revised.result["status"] == "model_error"
        assert revised.items == () and revised.pending is None and revised.last_target is None
        revised = c.send("retry", revised)
    assert revised.result["total_kcal"] == "497.0"
    assert model.inputs == [original, description] + ([description] if fails_first else [])
    assert state.draft == original


@pytest.mark.parametrize("prefix", ["replace meal with", "my meal is"])
@pytest.mark.parametrize("fails_first", [False, True])
def test_explicit_single_food_meal_replacement_removes_other_foods(prefix, fails_first):
    original = "100 g banana and 30 g dry oats"
    description = "200 g banana"
    responses = [raw(("banana", 100, "g"), ("dry oats", 30, "g"))]
    if fails_first:
        responses.append("broken output")
    c, model = controller(*responses, raw(("banana", 200, "g")))
    state = c.send(original)
    revised = c.send(f"{prefix} {description}", state)
    assert revised.draft == description
    if fails_first:
        assert revised.result["status"] == "model_error" and revised.items == ()
        assert revised.pending is None and revised.last_target is None
        revised = c.send("retry", revised)
    assert revised.result["total_kcal"] == "178.0"
    assert [item.food for item in revised.items] == ["banana"]
    assert model.inputs == [original, description] + ([description] if fails_first else [])


def test_bare_food_amount_corrects_only_matching_food():
    c, model = controller(
        raw(("banana", 100, "g"), ("dry oats", 30, "g")),
        raw(("banana", 200, "g"), ("dry oats", 30, "g")),
    )
    state = c.send("100 g banana and 30 g dry oats")
    corrected = c.send("200 g banana", state)
    assert corrected.draft == "200 g banana and 30 g dry oats"
    assert corrected.items[1] == state.items[1]
    assert model.inputs[-1] == corrected.draft


@pytest.mark.parametrize("food", ["grilled chicken breast", "chicken breast grilled"])
def test_explicit_grilled_chicken_word_order_needs_no_preparation_question(food):
    response = raw((food, 100, "g"))
    c, model = controller(response)
    description = f"100g {food}"
    state = c.send(description)
    assert state.pending is None
    assert state.result["status"] == "complete"
    assert state.result["total_kcal"] == "151.0"
    assert state.result["items"][0]["food"] == food
    assert (
        state.result["items"][0]["fdc_id"]
        == c.service.catalog.resolve("grilled chicken breast").fdc_id
    )
    assert state.result["raw_output"] == response
    assert state.model_result["raw_output"] == response
    assert model.inputs == [description]


@pytest.mark.parametrize(
    "food",
    [
        "chicken breast grilled with sauce",
        "breaded chicken breast grilled",
        "raw chicken breast grilled",
    ],
)
def test_modified_reverse_chicken_remains_unresolved(food):
    c, _ = controller(raw((food, 100, "g")))
    state = c.send(f"100 g {food}")
    assert state.pending.field == "preparation"
    assert state.result["status"] == "incomplete"
    assert state.result["total_kcal"] is None


@pytest.mark.parametrize(
    "unresolved,expected_choice",
    [
        ("beef", "grilled lean beef tenderloin steak"),
        ("pork", "roasted lean pork tenderloin"),
        ("quinoa", "cooked quinoa"),
        ("milk", "skim milk"),
    ],
)
def test_food_family_guidance_lists_relevant_exact_choices_without_autoaccepting(
    unresolved, expected_choice
):
    c, model = controller(raw((unresolved, 100, "g")))
    state = c.send(f"100 g {unresolved}")
    assert state.pending.field == "food"
    assert state.items[0].food == unresolved
    assert state.result["total_kcal"] is None
    question = state.history[-1]["content"]
    assert expected_choice in question
    assert "Try banana" not in question
    unchanged = c.send("anything similar", state)
    assert unchanged.items == state.items
    assert unchanged.pending == state.pending
    assert len(model.inputs) == 1


def test_expanded_food_choice_keeps_confirmed_quantity_and_rechecks_model():
    c, model = controller(raw(("pork", 250, "g")), raw(("roasted lean pork tenderloin", 250, "g")))
    state = c.send("250 g pork")
    completed = c.send("roasted lean pork tenderloin", state)
    assert completed.items[0].quantity == state.items[0].quantity
    assert completed.items[0].unit == state.items[0].unit
    assert completed.pending is None
    assert completed.result["total_kcal"] == "357.5"
    assert completed.result["items"][0]["fdc_id"] == "168250"
    assert model.inputs == ["250 g pork", "250 g roasted lean pork tenderloin"]
