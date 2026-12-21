import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from calorie_counter.cli import main
from calorie_counter.runtime import LocalModel, RuntimeConfig, messages, package_versions
from calorie_counter.training import ValidationRecorder, train, training_config


def test_runtime_config_rejects_incompatible_backend_and_unsupported_limits():
    for kwargs in (
        {"backend": "bad"},
        {"max_tokens": 0},
        {"backend": "transformers", "adapter": "mlx-adapter"},
    ):
        with pytest.raises(ValueError):
            RuntimeConfig("model", **kwargs)
    assert messages("100 g banana")[1] == {"role": "user", "content": "100 g banana"}
    assert package_versions()["gradio"]


def test_missing_local_weights_and_missing_adapter_are_visible(tmp_path):
    with pytest.raises(RuntimeError, match="unavailable"):
        LocalModel(RuntimeConfig(str(tmp_path / "none"))).generate("banana")
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(RuntimeError, match="Adapter"):
        LocalModel(RuntimeConfig(str(tmp_path), adapter=str(tmp_path / "bad"))).generate("banana")


def fake_mlx(monkeypatch):
    state = {"loads": 0, "prompts": [], "saved": []}
    mx = ModuleType("mlx.core")
    mx.reset_peak_memory = lambda: None
    mx.get_peak_memory = lambda: 4096
    mx.save_safetensors = lambda path, weights: Path(path).write_text(json.dumps(weights))
    mx.random = SimpleNamespace(seed=lambda _: None)
    mlx = ModuleType("mlx")
    mlx.core = mx
    utils = ModuleType("mlx.utils")
    utils.tree_flatten = lambda x: list(x.items())
    lm = ModuleType("mlx_lm")

    class Tokenizer:
        all_special_ids = [128]
        eos_token_id = 128

        def __len__(self):
            return 129

        def encode(self, text, **kwargs):
            return [ord(character) for character in text]

        def decode(self, ids, **kwargs):
            return "".join(chr(token) for token in ids if token != 128)

        def apply_chat_template(self, chat, **kwargs):
            if kwargs.get("tokenize") is False:
                state["prompts"].append(chat)
                return "formatted prompt"
            return [1, 2, 3]

    def load(*args, **kwargs):
        state["loads"] += 1
        return SimpleNamespace(
            trainable_parameters=lambda: {"layer": state.get("step", 0)}
        ), Tokenizer()

    def generate(model, tokenizer, **kwargs):
        state["sampling"] = kwargs
        return '{"items":[]}'

    lm.load = load
    lm.generate = generate
    sampler = ModuleType("mlx_lm.sample_utils")
    sampler.make_sampler = lambda **kwargs: kwargs
    for name, module in {
        "mlx": mlx,
        "mlx.core": mx,
        "mlx.utils": utils,
        "mlx_lm": lm,
        "mlx_lm.sample_utils": sampler,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return state, lm


def test_mlx_adapter_runtime_loads_once_uses_greedy_sampling_and_preserves_output(
    tmp_path, monkeypatch
):
    state, _ = fake_mlx(monkeypatch)
    (tmp_path / "config.json").write_text('{"dtype":"bfloat16"}')
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    model = LocalModel(RuntimeConfig(str(tmp_path), adapter=str(adapter)))
    first, second = model.generate("banana"), model.generate("rice")
    assert state["loads"] == 1
    assert first.text == second.text == '{"items":[]}'
    assert first.peak_mlx_bytes == 4096
    assert first.process_peak_rss_bytes > 0
    assert state["sampling"]["sampler"] == {"temp": 0}
    assert state["sampling"]["max_tokens"] == 512
    assert [prompt[1]["content"] for prompt in state["prompts"]] == ["banana", "rice"]
    assert model.metadata()["model_dtype"] == "bfloat16"


@pytest.mark.parametrize("retry", [False, True])
def test_transformers_backend_accepts_merged_weights_and_slices_prompt(
    tmp_path, monkeypatch, retry
):
    from contextlib import nullcontext

    state = {}
    (tmp_path / "config.json").write_text("{}")
    module = ModuleType("transformers")

    class Inputs(dict):
        input_ids = SimpleNamespace(shape=(1, 8))

        def to(self, device):
            return self

    class Tokenizer:
        all_special_ids = [128]
        eos_token_id = 128

        def __len__(self):
            return 129

        def encode(self, text, **kwargs):
            return [ord(character) for character in text]

        def apply_chat_template(self, chat, **kwargs):
            state.setdefault("chats", []).append(chat)
            return "prompt"

        def __call__(self, *args, **kwargs):
            return Inputs(input_ids=self.input_ids if hasattr(self, "input_ids") else "ids")

        def decode(self, ids, **kwargs):
            if isinstance(ids, list):
                return "".join(chr(token) for token in ids if token != 128)
            state["sliced"] = ids
            state["decodes"] = state.get("decodes", 0) + 1
            return "not json" if retry and state["decodes"] == 1 else '{"items":[]}'

    class Output:
        def __getitem__(self, key):
            assert key == (0, slice(8, None))
            return "new tokens"

    class Model:
        device = SimpleNamespace(type="cpu")

        def eval(self):
            pass

        def generate(self, **kwargs):
            state["generation"] = kwargs
            return Output()

    module.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **k: Tokenizer())
    module.AutoModelForCausalLM = SimpleNamespace(from_pretrained=lambda *a, **k: Model())
    torch = ModuleType("torch")
    torch.inference_mode = nullcontext
    monkeypatch.setitem(sys.modules, "transformers", module)
    monkeypatch.setitem(sys.modules, "torch", torch)
    result = LocalModel(
        RuntimeConfig(str(tmp_path), backend="transformers", retry_invalid_extraction=retry)
    ).generate("meal")
    assert result.text == '{"items":[]}'
    assert state["generation"]["do_sample"] is False
    assert state["sliced"] == "new tokens"
    assert result.peak_mlx_bytes is None
    assert state["decodes"] == (2 if retry else 1)
    assert result.initial_raw_output == ("not json" if retry else None)
    assert state["chats"][0] == messages("meal")


def make_training_inputs(tmp_path):
    model, data, output = (tmp_path / p for p in ("model", "data", "output"))
    model.mkdir()
    data.mkdir()
    (model / "config.json").write_text('{"dtype":"bfloat16"}')
    for split in ("train", "valid"):
        (data / f"{split}.jsonl").write_text(
            json.dumps(
                {
                    "messages": messages("100 g banana")
                    + [{"role": "assistant", "content": '{"items":[]}'}]
                }
            )
            + "\n"
        )
    (data / "manifest.json").write_text("{}")
    return model, data, output


def test_training_config_records_defaults_and_rejects_changed_representation(tmp_path):
    model, data, output = make_training_inputs(tmp_path)
    config = training_config(Path("configs/lora.yaml"), model, data, output, 1)
    assert config["num_layers"] == 4
    assert config["mask_prompt"] is True
    assert config["report_to"] is None
    assert config["lora_parameters"]["rank"] == 8
    assert training_config(Path("configs/lora.yaml"), model, data, output)["iters"] == 100
    (model / "config.json").write_text('{"quantization":{"bits":4}}')
    with pytest.raises(ValueError, match="unquantized"):
        training_config(Path("configs/lora.yaml"), model, data, output)
    (data / "train.jsonl").unlink()
    with pytest.raises(ValueError, match="Missing"):
        training_config(Path("configs/lora.yaml"), model, data, output)


@pytest.mark.parametrize("iters", [1, 100, 101, 759])
def test_training_config_accepts_positive_update_counts(tmp_path, iters):
    model, data, output = make_training_inputs(tmp_path)
    assert training_config(Path("configs/lora.yaml"), model, data, output, iters)["iters"] == iters


@pytest.mark.parametrize("iters", [0, -1, 1.5, True])
def test_training_config_rejects_invalid_update_counts(tmp_path, iters):
    model, data, output = make_training_inputs(tmp_path)
    with pytest.raises(ValueError, match="positive integer"):
        training_config(Path("configs/lora.yaml"), model, data, output, iters)


def test_validation_only_selection_saves_actual_weights_and_keeps_best_separate(tmp_path):
    model = {"weight": 0}
    (tmp_path / "adapter_config.json").write_text('{"rank":8}')
    recorder = ValidationRecorder(
        model, tmp_path, lambda model, path: path.write_text(json.dumps(model))
    )
    recorder.on_val_loss_report({"iteration": 0, "val_loss": 2.0})
    model["weight"] = 1
    recorder.on_train_loss_report({"iteration": 1, "train_loss": 1.0})
    recorder.on_val_loss_report({"iteration": 1, "val_loss": 1.0})
    model["weight"] = 2
    recorder.on_val_loss_report({"iteration": 2, "val_loss": 1.5})
    assert recorder.best_iteration == 1
    assert json.loads((tmp_path / "best/adapters.safetensors").read_text()) == {"weight": 1}
    assert json.loads((tmp_path / "best/selection.json").read_text())["completed_updates"] == 1
    assert len((tmp_path / "metrics.jsonl").read_text().splitlines()) == 4


def test_training_boundary_runs_installed_api_and_records_selected_adapter(tmp_path, monkeypatch):
    state, lm = fake_mlx(monkeypatch)
    model, data, output = make_training_inputs(tmp_path)
    lora = ModuleType("mlx_lm.lora")
    lora.CONFIG_DEFAULTS = {}

    def training(args, model, train_set, valid_set, training_callback):
        assert args.mask_prompt and args.report_to is None
        assert args.num_layers == 4
        (output / "adapter_config.json").write_text("{}")
        training_callback.on_val_loss_report({"iteration": 0, "val_loss": 2.0})
        state["step"] = 1
        training_callback.on_train_loss_report({"iteration": 1, "train_loss": 1.5})
        (output / "adapters.safetensors").write_text("final")

    lora.train_model = training
    datasets = ModuleType("mlx_lm.tuner.datasets")
    datasets.CacheDataset = lambda x: x
    datasets.load_dataset = lambda *a: (["train"], ["valid"], [])
    trainer = ModuleType("mlx_lm.tuner.trainer")
    trainer.evaluate = lambda *a, **kw: 1.0
    lmutils = ModuleType("mlx_lm.utils")
    lmutils.load = lm.load
    for name, module in {
        "mlx_lm.lora": lora,
        "mlx_lm.tuner.datasets": datasets,
        "mlx_lm.tuner.trainer": trainer,
        "mlx_lm.utils": lmutils,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    result = train(model, data, output, Path("configs/lora.yaml"), 1)
    assert state["loads"] == 1
    assert result["selected_completed_updates"] == 1
    assert result["selected_validation_loss"] == 1.0
    assert result["adapter_sha256"]
    assert json.loads((output / "run.json").read_text())["sequence_lengths"]["train"]["max"] == 3
    assert (output / "adapters.safetensors").read_text() == "final"
    with pytest.raises(ValueError, match="empty output"):
        train(model, data, output, Path("configs/lora.yaml"), 1)


def test_cli_data_evaluation_train_and_local_serve_dispatch(tmp_path, monkeypatch, capsys):
    from calorie_counter import app, data, evaluation, training

    called = {}
    monkeypatch.setattr(data, "prepare", lambda *args: {"counts": {"train": 3}})
    main(["prepare-data", "--source", str(tmp_path / "source")])
    assert json.loads(capsys.readouterr().out)["counts"]["train"] == 3
    monkeypatch.setattr(training, "train", lambda *args: {"selected_completed_updates": 1})
    main(["train", "--model", str(tmp_path), "--output", str(tmp_path / "out")])
    assert json.loads(capsys.readouterr().out)["selected_completed_updates"] == 1
    monkeypatch.setattr(
        evaluation,
        "evaluate_file",
        lambda service, *args: (
            called.update(evaluation_retry=service.model.config.retry_invalid_extraction)
            or {"counts": {"correct": 1}, "rates": {}}
        ),
    )
    main(["evaluate", "--model", str(tmp_path), "--output", str(tmp_path / "eval")])
    assert json.loads(capsys.readouterr().out)["counts"]["correct"] == 1
    monkeypatch.setattr(
        app,
        "launch",
        lambda service, port: called.update(
            port=port, serving_retry=service.model.config.retry_invalid_extraction
        ),
    )
    main(["serve", "--model", str(tmp_path), "--port", "7899"])
    assert called["port"] == 7899
    assert called["evaluation_retry"] is False
    assert called["serving_retry"] is True


def test_serving_format_retry_keeps_both_outputs_and_original_meal(tmp_path, monkeypatch):
    from calorie_counter.runtime import EXTRACTION_RETRY_INSTRUCTION
    from calorie_counter.service import MealService

    state, lm = fake_mlx(monkeypatch)
    (tmp_path / "config.json").write_text("{}")
    meal = "100 g chicken breast grilled and 100 g cooked white rice"
    broken = '{"items":[{"food":"cooked white rice","quantity":10\n0,"unit":"g"}]}'
    good = json.dumps(
        {
            "items": [
                {"food": "chicken breast grilled", "quantity": 100, "unit": "g"},
                {"food": "cooked white rice", "quantity": 100, "unit": "g"},
            ]
        }
    )
    outputs = iter([broken, good])
    lm.generate = lambda *args, **kwargs: next(outputs)
    model = LocalModel(RuntimeConfig(str(tmp_path), retry_invalid_extraction=True))
    result = MealService(model).analyze(meal)
    assert result["status"] == "complete"
    assert result["total_kcal"] == "281.0"
    assert result["generation_attempts"] == [broken, good]
    assert result["raw_output"] == good
    assert "initial_raw_output" not in result["metrics"]
    assert state["loads"] == 1
    assert state["prompts"][0] == messages(meal)
    assert state["prompts"][1] == messages(meal) + [
        {"role": "assistant", "content": broken},
        {"role": "user", "content": EXTRACTION_RETRY_INSTRUCTION},
    ]
    assert model.metadata()["retry_invalid_extraction"] is True
    assert model.metadata()["extraction_retry_instruction"] == EXTRACTION_RETRY_INSTRUCTION


@pytest.mark.parametrize(
    "enabled,first",
    [
        (False, "not json"),
        (False, "[]"),
        (False, '{"items":"wrong schema"}'),
        (False, '{"items":[{"food":"cooked white rice","quantity":10,"unit":"g"}]}'),
    ],
)
def test_evaluation_does_not_retry_invalid_extraction(tmp_path, monkeypatch, enabled, first):
    from calorie_counter.service import MealService

    state, lm = fake_mlx(monkeypatch)
    (tmp_path / "config.json").write_text("{}")
    calls = []
    lm.generate = lambda *args, **kwargs: calls.append(1) or first
    result = MealService(
        LocalModel(RuntimeConfig(str(tmp_path), retry_invalid_extraction=enabled))
    ).analyze("100 g cooked white rice")
    assert result["status"] == "model_error"
    assert result["raw_output"] == first
    assert "generation_attempts" not in result
    assert len(calls) == len(state["prompts"]) == 1


def test_format_retry_stops_after_one_failure_and_never_repairs_numbers(tmp_path, monkeypatch):
    from calorie_counter.service import MealService

    state, lm = fake_mlx(monkeypatch)
    (tmp_path / "config.json").write_text("{}")
    broken = '{"items":[{"food":"cooked white rice","quantity":10\n0,"unit":"g"}]}'
    calls = []
    lm.generate = lambda *args, **kwargs: calls.append(1) or broken
    result = MealService(
        LocalModel(RuntimeConfig(str(tmp_path), retry_invalid_extraction=True))
    ).analyze("100 g cooked white rice")
    assert result["status"] == "model_error"
    assert result["total_kcal"] is None
    assert result["generation_attempts"] == [broken, broken]
    assert len(calls) == len(state["prompts"]) == 2


@pytest.mark.parametrize(
    "wrong_item",
    [
        {"food": "cooked white rice", "quantity": 10, "unit": "g"},
        {"food": "rice", "quantity": 100, "unit": "rice"},
        {"food": "banana", "quantity": 100, "unit": "g"},
    ],
)
def test_format_retry_remains_subject_to_original_amount_guard(tmp_path, monkeypatch, wrong_item):
    from calorie_counter.service import MealService

    _, lm = fake_mlx(monkeypatch)
    (tmp_path / "config.json").write_text("{}")
    wrong = json.dumps({"items": [wrong_item]})
    outputs = iter(["not json", wrong])
    lm.generate = lambda *args, **kwargs: next(outputs)
    result = MealService(
        LocalModel(RuntimeConfig(str(tmp_path), retry_invalid_extraction=True))
    ).analyze("100 g cooked white rice")
    assert result["status"] == "model_error"
    assert result["total_kcal"] is None
    assert result["generation_attempts"] == ["not json", wrong]
    assert result["message"]


def test_format_retry_failure_preserves_original_output(tmp_path, monkeypatch):
    from calorie_counter.service import MealService

    _, lm = fake_mlx(monkeypatch)
    (tmp_path / "config.json").write_text("{}")
    outputs = iter(["not json", RuntimeError("retry failed")])

    def generate(*args, **kwargs):
        result = next(outputs)
        if isinstance(result, Exception):
            raise result
        return result

    lm.generate = generate
    result = MealService(
        LocalModel(RuntimeConfig(str(tmp_path), retry_invalid_extraction=True))
    ).analyze("100 g cooked white rice")
    assert result["status"] == "model_error"
    assert result["total_kcal"] is None
    assert result["raw_output"] == "not json"
    assert result["generation_attempts"] == ["not json"]
    assert result["extraction_retry_error"] == "RuntimeError: retry failed"


def test_format_retry_metrics_combine_attempt_latency_and_peak(monkeypatch):
    from calorie_counter.runtime import Generation

    model = LocalModel(RuntimeConfig("unused", retry_invalid_extraction=True))
    model._loaded = object(), object()
    monkeypatch.setattr(
        "calorie_counter.structured.build_tokenizer_data", lambda tokenizer: object()
    )
    monkeypatch.setattr("calorie_counter.structured.retry_processor", lambda *args: object())
    outputs = iter(
        [
            Generation("not json", 1.25, peak_mlx_bytes=200, process_peak_rss_bytes=300),
            Generation('{"items":[]}', 2.5, peak_mlx_bytes=100, process_peak_rss_bytes=400),
        ]
    )
    model._generate = lambda *args: next(outputs)
    result = model.generate("not a meal")
    assert result.latency_seconds == 3.75
    assert result.peak_mlx_bytes == 200
    assert result.process_peak_rss_bytes == 400


@pytest.mark.parametrize(
    "meal,broken,good,total",
    [
        (
            "1 medium banana",
            {"food": "ba", "quantity": 1, "unit": "medium"},
            {"food": "banana", "quantity": 1, "unit": "medium"},
            "105.0",
        ),
        (
            "1 large hard-boiled egg",
            {"food": "hard-boiled egg", "quantity": 1, "unit": "hard-boiled egg"},
            {"food": "hard-boiled egg", "quantity": 1, "unit": "large"},
            "77.5",
        ),
        (
            "200 g whole milk",
            {"food": "whole milk", "quantity": 20, "unit": "g"},
            {"food": "whole milk", "quantity": 200, "unit": "g"},
            "122.0",
        ),
    ],
)
def test_serving_retries_rejected_food_amount_and_unit_once(
    tmp_path, monkeypatch, meal, broken, good, total
):
    from calorie_counter.service import MealService

    state, lm = fake_mlx(monkeypatch)
    (tmp_path / "config.json").write_text("{}")
    bad_raw, good_raw = [json.dumps({"items": [item]}) for item in (broken, good)]
    outputs = iter([bad_raw, good_raw])
    lm.generate = lambda *args, **kwargs: next(outputs)
    result = MealService(
        LocalModel(RuntimeConfig(str(tmp_path), retry_invalid_extraction=True))
    ).analyze(meal)
    assert result["status"] == "complete"
    assert result["total_kcal"] == total
    assert result["generation_attempts"] == [bad_raw, good_raw]
    assert result["initial_validation_error"]
    assert "initial_validation_error" not in result["metrics"]
    assert len(state["prompts"]) == 2


@pytest.mark.parametrize(
    "meal,item",
    [
        ("some cooked white rice", {"food": "cooked white rice", "quantity": None, "unit": None}),
        ("100 g chicken broth", {"food": "chicken broth", "quantity": 100, "unit": "g"}),
        ("1 cup cooked quinoa", {"food": "cooked quinoa", "quantity": 1, "unit": "cup"}),
    ],
)
def test_serving_does_not_retry_legitimate_missing_or_unsupported_food_details(
    tmp_path, monkeypatch, meal, item
):
    from calorie_counter.service import MealService

    state, lm = fake_mlx(monkeypatch)
    (tmp_path / "config.json").write_text("{}")
    raw = json.dumps({"items": [item]})
    lm.generate = lambda *args, **kwargs: raw
    result = MealService(
        LocalModel(RuntimeConfig(str(tmp_path), retry_invalid_extraction=True))
    ).analyze(meal)
    assert result["status"] == "incomplete"
    assert result["total_kcal"] is None
    assert "generation_attempts" not in result
    assert len(state["prompts"]) == 1


@pytest.mark.parametrize("first", ["[]", '{"items":"wrong schema"}'])
def test_serving_retries_invalid_json_schema_once(tmp_path, monkeypatch, first):
    from calorie_counter.service import MealService

    state, lm = fake_mlx(monkeypatch)
    (tmp_path / "config.json").write_text("{}")
    good = '{"items":[{"food":"cooked white rice","quantity":100,"unit":"g"}]}'
    outputs = iter([first, good])
    lm.generate = lambda *args, **kwargs: next(outputs)
    result = MealService(
        LocalModel(RuntimeConfig(str(tmp_path), retry_invalid_extraction=True))
    ).analyze("100 g cooked white rice")
    assert result["total_kcal"] == "130.0"
    assert result["generation_attempts"] == [first, good]
    assert len(state["prompts"]) == 2


def test_tokenizer_data_is_cached_but_retry_state_is_fresh_per_request(tmp_path, monkeypatch):
    from calorie_counter import structured
    from calorie_counter.service import MealService

    state, lm = fake_mlx(monkeypatch)
    (tmp_path / "config.json").write_text("{}")
    built, processors = [], []
    data = object()
    monkeypatch.setattr(structured, "build_tokenizer_data", lambda tok: built.append(tok) or data)

    def make_processor(tokenizer_data, text, backend):
        assert tokenizer_data is data
        processor = object()
        processors.append((text, processor))
        return processor

    monkeypatch.setattr(structured, "retry_processor", make_processor)
    outputs = iter(["not json", '{"items":[]}', "not json", '{"items":[]}'])
    calls = []

    def generate(*args, **kwargs):
        calls.append(kwargs)
        return next(outputs)

    lm.generate = generate
    service = MealService(LocalModel(RuntimeConfig(str(tmp_path), retry_invalid_extraction=True)))
    service.extract("not a meal")
    service.extract("another non meal")
    assert len(built) == state["loads"] == 1
    assert [text for text, _ in processors] == ["not a meal", "another non meal"]
    assert processors[0][1] is not processors[1][1]
    assert "logits_processors" not in calls[0] and "logits_processors" not in calls[2]
    assert calls[1]["logits_processors"] == [processors[0][1]]
    assert calls[3]["logits_processors"] == [processors[1][1]]
