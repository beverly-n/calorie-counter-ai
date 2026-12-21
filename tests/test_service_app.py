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


def test_service_calculates_and_summarizes_valid_model_result():
    service = MealService(FixedModel('{"items":[{"food":"banana","quantity":100,"unit":"g"}]}'))
    extraction = service.extract("100 g banana")
    assert extraction["items"] == [{"food": "banana", "quantity": "100", "unit": "g"}]
    result = service.analyze("100 g banana")
    assert result["total_kcal"] == "89.0"
    assert result["metrics"]["process_peak_rss_bytes"] == 456
    assert "89.0 kcal" in summary(result)
    incomplete = MealService(FixedModel('{"items":[]}')).analyze("anything")
    assert "Known subtotal: 0.0" in summary(incomplete)
    assert summary({"status": "input_error", "message": "bad"}) == "bad"


def test_real_gradio_build_has_named_json_apis_and_visible_screen():
    demo = build_app(MealService(FixedModel('{"items":[]}')))
    info = demo.get_api_info()
    assert {"/extract", "/analyze"} <= set(info["named_endpoints"])
    assert info["named_endpoints"]["/analyze"]["parameters"][0]["parameter_name"] == "text"
    config = demo.get_config_file()
    assert any(
        c["type"] == "textbox" and c["props"]["label"] == "Your meal" for c in config["components"]
    )
    assert any(c["type"] == "json" for c in config["components"])
    demo.close()
