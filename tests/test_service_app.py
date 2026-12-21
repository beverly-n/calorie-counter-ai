import json

import pytest

from calorie_counter.app import build_app, summary
from calorie_counter.runtime import Generation
from calorie_counter.service import MealService


class FixedModel:
    def __init__(self, raw):
        self.raw = raw
        self.calls = 0

    def generate(self, text):
        self.calls += 1
        if isinstance(self.raw, Exception):
            raise self.raw
        return Generation(self.raw, 0.25, 0.5, 123, 456)


def test_service_exposes_model_failure_and_raw_parse_failure():
    unavailable = MealService(FixedModel(RuntimeError("weights missing")))
    result = unavailable.analyze("100 g banana")
    assert result["status"] == "model_error"
    assert "weights missing" in result["message"]
    assert result["total_kcal"] is None
    malformed = MealService(FixedModel("bad model output")).analyze("100 g banana")
    assert malformed["status"] == "model_error"
    assert malformed["raw_output"] == "bad model output"
    assert malformed["metrics"]["latency_seconds"] == 0.25


def test_input_failure_does_not_load_model():
    model = FixedModel("never called")
    result = MealService(model).extract(" ")
    assert result["status"] == "input_error"
    assert model.calls == 0


@pytest.mark.parametrize(
    ("text", "items"),
    [
        (
            "some cooked white rice and a piece of roasted chicken breast",
            [
                {"food": "cooked white rice", "quantity": 100, "unit": "g"},
                {"food": "roasted chicken breast", "quantity": 100, "unit": "g"},
            ],
        ),
        (
            "50 g dry oats and 200 g whole milk",
            [
                {"food": "dry oats", "quantity": 50, "unit": "g"},
                {"food": "whole milk", "quantity": 20, "unit": "g"},
            ],
        ),
        (
            "150 g cooked white rice and 100 g roasted chicken breast",
            [
                {"food": "cooked white rice", "quantity": 100, "unit": "g"},
                {"food": "roasted chicken breast", "quantity": 150, "unit": "g"},
            ],
        ),
    ],
)
def test_quantity_grounding_blocks_invented_or_wrong_food_amounts(text, items):
    raw = json.dumps({"items": items})
    service = MealService(FixedModel(raw))
    for result in (service.extract(text), service.analyze(text)):
        assert result["status"] == "model_error"
        assert result["items"] == []
        assert result["raw_output"] == raw
        assert "grams" in result["message"]
    assert service.analyze(text)["total_kcal"] is None


def test_service_calculates_and_summarizes_valid_model_result():
    service = MealService(FixedModel('{"items":[{"food":"banana","quantity":100,"unit":"g"}]}'))
    extraction = service.extract("100 g banana")
    assert extraction["items"] == [{"food": "banana", "quantity": "100", "unit": "g"}]
    result = service.analyze("100 g banana")
    assert result["total_kcal"] == "89.0"
    assert result["metrics"]["process_peak_rss_bytes"] == 456
    assert "89.0 kcal" in summary(result)
    incomplete = MealService(FixedModel('{"items":[]}')).analyze("anything")
    assert "No foods could be counted" in summary(incomplete)
    assert summary({"status": "input_error", "message": "bad"}) == "bad"


@pytest.mark.parametrize(
    ("text", "items"),
    [
        ("500 g ground beef", [{"food": "ground beef", "quantity": 500, "unit": "g"}]),
        ("1 cup olive oil", [{"food": "olive oil", "quantity": 1, "unit": "cup"}]),
        ("olive oil", [{"food": "olive oil", "quantity": None, "unit": None}]),
    ],
)
def test_uncounted_headline_preserves_specific_reasons(text, items):
    result = MealService(FixedModel(json.dumps({"items": items}))).analyze(text)
    headline = summary(result)
    assert result["status"] == "incomplete"
    assert "No foods could be counted" in headline
    assert "0.0" not in headline
    assert "Add grams" not in headline
    assert result["items"][0]["uncounted_reason"]


@pytest.mark.parametrize(("amount", "subtotal"), [(10, "88.4"), (0.000001, "0.0")])
def test_partial_headline_uses_counted_items_even_when_display_rounds_to_zero(amount, subtotal):
    items = [
        {"food": "olive oil", "quantity": amount, "unit": "g"},
        {"food": "ground beef", "quantity": 500, "unit": "g"},
    ]
    result = MealService(FixedModel(json.dumps({"items": items}))).analyze(
        f"{amount:.6f} g olive oil and 500 g ground beef"
    )
    assert result["status"] == "incomplete"
    assert f"Known subtotal: {subtotal} kcal" in summary(result)
    assert "No foods could be counted" not in summary(result)
    assert result["items"][0]["kcal"] == subtotal


def test_real_gradio_build_has_named_json_apis_and_visible_screen():
    demo = build_app(MealService(FixedModel('{"items":[]}')))
    info = demo.get_api_info()
    assert {"/extract", "/analyze", "/conversation", "/edit_meal", "/new_meal"} <= set(
        info["named_endpoints"]
    )
    assert info["named_endpoints"]["/analyze"]["parameters"][0]["parameter_name"] == "text"
    config = demo.get_config_file()
    textboxes = [c for c in config["components"] if c["type"] == "textbox"]
    assert [c["props"]["label"] for c in textboxes] == ["Message"]
    assert any(c["type"] == "json" for c in config["components"])
    assert [c["props"]["value"] for c in config["components"] if c["type"] == "button"] == ["Send"]
    meal_summary = next(
        c
        for c in config["components"]
        if c["type"] == "markdown" and "### Current meal" in c["props"].get("value", "")
    )
    assert meal_summary["props"]["container"] is False
    assert "No meal yet." in meal_summary["props"]["value"]
    import asyncio

    example = next(fn for fn in demo.fns.values() if fn.fn.__name__ == "load_example")
    selected = asyncio.run(demo.process_api(example, [0]))["data"]
    assert example.outputs[0].label == "Message"
    assert selected[0]["value"] == "150 g cooked white rice and 100 g roasted chicken breast"
    demo.close()


@pytest.mark.parametrize(
    "food", ["ground beef", "raw ground beef", "cooked ground beef", "GROUND   BEEF"]
)
def test_unqualified_beef_headline_requests_preparation_and_lean_percentage(food):
    items = [{"food": food, "quantity": 500, "unit": "g"}]
    result = MealService(FixedModel(json.dumps({"items": items}))).analyze(f"500 g {food}")
    headline = summary(result)
    assert result["status"] == "incomplete"
    assert result["total_kcal"] is None
    assert result["items"][0]["kcal"] is None
    assert "No foods could be counted" in headline
    assert "raw or cooked" in headline
    assert "lean percentage" in headline
    assert "Supported example: 500 g raw 90% lean ground beef" in headline
    assert "0.0 kcal" not in headline


def test_partial_rice_beef_headline_preserves_subtotal_and_clarifies_beef():
    items = [
        {"food": "cooked white rice", "quantity": 150, "unit": "g"},
        {"food": "ground beef", "quantity": 500, "unit": "g"},
    ]
    result = MealService(FixedModel(json.dumps({"items": items}))).analyze(
        "150 g cooked white rice and 500 g ground beef"
    )
    headline = summary(result)
    assert result["status"] == "incomplete"
    assert result["total_kcal"] is None
    assert result["items"][1]["kcal"] is None
    assert "Known subtotal: 195.0 kcal" in headline
    assert "Uncounted foods are excluded" in headline
    assert "raw or cooked" in headline
    assert "lean percentage" in headline


def test_qualified_raw_beef_headline_remains_complete():
    items = [{"food": "raw 90% lean ground beef", "quantity": 500, "unit": "g"}]
    result = MealService(FixedModel(json.dumps({"items": items}))).analyze(
        "500 g raw 90% lean ground beef"
    )
    assert result["status"] == "complete"
    assert summary(result) == (
        f"Estimated total: {result['total_kcal']} kcal. USDA generic food averages."
    )
    assert result["items"][0]["kcal"] == result["total_kcal"]


def test_unrelated_unknown_headline_has_no_beef_guidance():
    items = [{"food": "mystery stew", "quantity": 500, "unit": "g"}]
    result = MealService(FixedModel(json.dumps({"items": items}))).analyze("500 g mystery stew")
    headline = summary(result)
    assert "mystery stew" in headline
    assert "could not match this food in our saved nutrition catalog" in headline
    assert "ground beef" not in headline
    assert summary({"status": "model_error", "message": "bad"}) == "bad"


@pytest.mark.parametrize("food", ["cooked chicken breast", "chicken"])
def test_unqualified_chicken_headline_requests_preparation(food):
    items = [{"food": food, "quantity": 500, "unit": "g"}]
    result = MealService(FixedModel(json.dumps({"items": items}))).analyze(f"500 g {food}")
    headline = summary(result)
    assert result["status"] == "incomplete"
    assert result["total_kcal"] is None
    assert result["items"][0]["kcal"] is None
    assert "No foods could be counted" in headline
    if food == "cooked chicken breast":
        assert "For cooked chicken breast" in headline
        assert "Is the chicken breast raw or cooked" not in headline
    else:
        assert "raw or cooked" in headline
    assert "preparation" in headline
    assert "Supported example: 100 g grilled chicken breast" in headline
    assert "ground beef" not in headline
    assert "0.0 kcal" not in headline


def test_partial_rice_cooked_chicken_headline_preserves_subtotal_and_clarifies_preparation():
    items = [
        {"food": "cooked white rice", "quantity": 150, "unit": "g"},
        {"food": "cooked chicken breast", "quantity": 500, "unit": "g"},
    ]
    result = MealService(FixedModel(json.dumps({"items": items}))).analyze(
        "150 g cooked white rice and 500 g cooked chicken breast"
    )
    headline = summary(result)
    assert result["status"] == "incomplete"
    assert result["total_kcal"] is None
    assert result["items"][1]["kcal"] is None
    assert "Known subtotal: 195.0 kcal" in headline
    assert "Uncounted foods are excluded" in headline
    assert "Supported example: 100 g grilled chicken breast" in headline


def test_qualified_roasted_chicken_headline_remains_complete():
    items = [{"food": "roasted chicken breast", "quantity": 500, "unit": "g"}]
    result = MealService(FixedModel(json.dumps({"items": items}))).analyze(
        "500 g roasted chicken breast"
    )
    assert result["status"] == "complete"
    assert summary(result) == "Estimated total: 825.0 kcal. USDA generic food averages."


def test_intro_explains_follow_ups_and_footer_keeps_nutrition_source():
    demo = build_app(MealService(FixedModel('{"items":[]}')))
    components = demo.get_config_file()["components"]
    markdown = [c["props"].get("value", "") for c in components if c["type"] == "markdown"]
    intro = markdown[0]
    assert "one follow-up at a time" in intro
    assert "full revised meal in Message" in intro
    assert '"200 g banana" keeps the other foods' in intro
    assert '"replace meal with 200 g banana"' in intro
    assert '"my meal is 200 g banana"' in intro
    assert "new meal" not in intro and "start over" not in intro
    assert "500 g grilled chicken breast" in intro
    assert any("saved USDA nutrition catalog" in text for text in markdown)
    assert any("does not search USDA live" in text for text in markdown)
    assert not any(c["type"] == "accordion" for c in components)
    assert not any("View supported foods and measures" in text for text in markdown)
    demo.close()


def test_incomplete_summary_explains_each_uncounted_food_without_json():
    items = [
        {"food": "cooked chicken breast", "quantity": 500, "unit": "g"},
        {"food": "mystery stew", "quantity": 100, "unit": "g"},
        {"food": "dry oats", "quantity": None, "unit": None},
        {"food": "olive oil", "quantity": 1, "unit": "cup"},
    ]
    result = MealService(FixedModel(json.dumps({"items": items}))).analyze(
        "500 g cooked chicken breast and 100 g mystery stew and dry oats and 1 cup olive oil"
    )
    headline = summary(result)
    assert "cooked chicken breast" in headline and "choose a supported preparation" in headline
    assert "mystery stew" in headline and "could not match this food" in headline
    assert "dry oats" in headline and "Amount is missing" in headline
    assert "olive oil" in headline and "Unit is missing or unsupported" in headline
    assert "Edit your full meal in Message and submit it again" in headline
    assert result["total_kcal"] is None


@pytest.mark.parametrize("food", ["chicken breast", "cooked chicken breast"])
def test_real_gradio_screen_callback_exposes_clarification_and_preserves_json(food):
    import asyncio

    service = MealService(
        FixedModel(json.dumps({"items": [{"food": food, "quantity": 500, "unit": "g"}]}))
    )
    demo = build_app(service)
    callback = next(fn for fn in demo.fns.values() if fn.fn.__name__ == "conversation")
    output = asyncio.run(demo.process_api(callback, [f"500 g {food}", None]))["data"]
    assert "How was" in output[1][-1]["content"][0]["text"]
    assert "roasted" in output[1][-1]["content"][0]["text"]
    assert len(output) == 6
    assert output[2] == f"### Current meal\n\n500 g {food}"
    assert output[5] == {"__type__": "update"}
    assert output[3] == "Waiting for your answer to the meal question above."
    assert "provide grams" not in output[3]
    assert "raw-weight estimate" not in output[3]
    assert output[4].root["status"] == "incomplete"
    assert output[4].root["total_kcal"] is None
    assert output[4].root["items"][0]["quantity"] == "500"
    assert output[4].root["model_extraction"]["raw_output"] == service.model.raw
    demo.close()


def test_uncounted_food_name_is_displayed_as_text():
    item = {
        "food": "<img src=x onerror=alert(1)> [click](https://example.com)",
        "kcal": None,
        "fdc_id": None,
        "quantity": "100",
        "uncounted_reason": "Food is unknown or ambiguous.",
    }
    headline = summary(
        {"status": "incomplete", "total_kcal": None, "known_subtotal_kcal": "0.0", "items": [item]}
    )
    assert "<img" not in headline
    assert "[click](https://example.com)" not in headline
    assert "could not match this food" in headline


def test_cooked_chicken_guidance_names_the_available_preparations():
    items = [{"food": "cooked chicken breast", "quantity": 100, "unit": "g"}]
    result = MealService(FixedModel(json.dumps({"items": items}))).analyze(
        "100 g cooked chicken breast"
    )
    headline = summary(result)
    assert result["status"] == "incomplete"
    assert result["total_kcal"] is None
    for method in ["roasted", "grilled", "stewed", "braised", "fried", "rotisserie"]:
        assert method in headline
    assert "Is the chicken breast raw or cooked" not in headline
    assert "meat only" in headline
    assert "100 g grilled chicken breast" in headline


@pytest.mark.parametrize("food", ["chicken breast", "CHICKEN   BREAST", "chicken breasts"])
def test_service_labels_bare_chicken_raw_assumption_without_rewriting_extraction(food):
    raw = json.dumps({"items": [{"food": food, "quantity": 500, "unit": "g"}]})
    service = MealService(FixedModel(raw))
    extraction = service.extract(f"500 g {food}")
    assert extraction["items"][0]["food"] == food
    result = service.analyze(f"500 g {food}")
    assert result["status"] == "complete"
    assert result["total_kcal"] == "600.0"
    assert result["items"][0]["food"] == food
    assert result["items"][0]["fdc_id"] == "171077"
    assert "Assumed raw weight" in result["items"][0]["assumption"]
    assert "Assumed raw weight" in summary(result)
    assert result["raw_output"] == raw


def test_partial_meal_shows_raw_assumption_alongside_uncounted_food():
    raw = json.dumps(
        {
            "items": [
                {"food": "chicken breast", "quantity": 100, "unit": "g"},
                {"food": "dry oats", "quantity": None, "unit": None},
            ]
        }
    )
    result = MealService(FixedModel(raw)).analyze("100 g chicken breast and dry oats")
    assert result["status"] == "incomplete"
    assert result["known_subtotal_kcal"] == "120.0"
    assert "Assumed raw weight" in summary(result)
    assert "dry oats" in summary(result) and "Amount is missing" in summary(result)


@pytest.mark.parametrize(
    "food,total", [("raw chicken breast", "120.0"), ("grilled chicken breast", "151.0")]
)
def test_explicit_preparations_have_no_raw_assumption(food, total):
    raw = json.dumps({"items": [{"food": food, "quantity": 100, "unit": "g"}]})
    result = MealService(FixedModel(raw)).analyze(f"100 g {food}")
    assert result["total_kcal"] == total
    assert result["items"][0]["assumption"] is None
    assert "Assumed raw weight" not in summary(result)


def test_real_gradio_screen_asks_preparation_instead_of_assuming_raw():
    import asyncio

    raw = '{"items":[{"food":"chicken breast","quantity":500,"unit":"g"}]}'
    demo = build_app(MealService(FixedModel(raw)))
    callback = next(fn for fn in demo.fns.values() if fn.fn.__name__ == "conversation")
    output = asyncio.run(demo.process_api(callback, ["500 g chicken breast", None]))["data"]
    assert "raw, roasted, grilled" in output[1][-1]["content"][0]["text"]
    assert output[4].root["total_kcal"] is None
    assert output[4].root["model_extraction"]["raw_output"] == raw
    assert "Assumed raw weight" not in output[3]
    demo.close()


@pytest.mark.parametrize(
    "text",
    [
        "100 g cooked chicken breast",
        "100 g chicken breast, cooked",
        "100 g chicken breast, air-fried",
        "100 g chicken breast, with gravy",
    ],
)
def test_model_omitting_preparation_cannot_turn_explicit_cooked_food_into_raw(text):
    raw = '{"items":[{"food":"chicken breast","quantity":100,"unit":"g"}]}'
    result = MealService(FixedModel(raw)).analyze(text)
    assert result["status"] in {"model_error", "incomplete"}
    assert result["total_kcal"] is None
    assert not any(item.get("assumption") for item in result["items"])
    assert result["raw_output"] == raw


def test_gradio_conversation_edit_reset_and_session_isolation():
    import asyncio

    from gradio.state_holder import SessionState

    class MealModel:
        def generate(self, text):
            responses = {
                "500 g chicken breast": (
                    '{"items":[{"food":"chicken breast","quantity":500,"unit":"g"}]}'
                ),
                "500 g roasted chicken breast": (
                    '{"items":[{"food":"roasted chicken breast","quantity":500,"unit":"g"}]}'
                ),
                "100 g banana": '{"items":[{"food":"banana","quantity":100,"unit":"g"}]}',
            }
            return Generation(responses[text], 0.25, 0.5, 123, 456)

    demo = build_app(MealService(MealModel()))
    first, second = SessionState(demo), SessionState(demo)
    callbacks = {fn.fn.__name__: fn for fn in demo.fns.values()}

    def call(name, inputs, session):
        return asyncio.run(demo.process_api(callbacks[name], inputs, state=session))["data"]

    call("conversation", ["500 g chicken breast", None], first)
    other = call("conversation", ["100 g banana", None], second)
    assert other[4].root["total_kcal"] == "89.0"
    roasted = call("conversation", ["roasted", None], first)
    assert roasted[2] == "### Current meal\n\n500 g roasted chicken breast"
    assert roasted[4].root["total_kcal"] == "825.0"
    edited = call("edit_meal", ["100 g banana", None], first)
    assert edited[2] == "### Current meal\n\n100 g banana"
    assert edited[4].root["total_kcal"] == "89.0"
    reset = call("new_meal", [], first)
    assert reset[1] == [] and reset[2] == "### Current meal\n\nNo meal yet."
    assert reset[3] == "" and reset[4] is None
    # Resetting the first session leaves the second session's confirmed meal intact.
    other = call("conversation", ["0 g", None], second)
    assert other[2] == "### Current meal\n\n100 g banana"
    assert other[4].root["items"][0]["food"] == "banana"
    assert other[4].root["total_kcal"] == "89.0"
    demo.close()
