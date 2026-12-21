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


def test_transformers_backend_accepts_merged_weights_and_slices_prompt(tmp_path, monkeypatch):
    from contextlib import nullcontext

    state = {}
    (tmp_path / "config.json").write_text("{}")
    module = ModuleType("transformers")

    class Inputs(dict):
        input_ids = SimpleNamespace(shape=(1, 8))

        def to(self, device):
            return self

    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return "prompt"

        def __call__(self, *args, **kwargs):
            return Inputs(input_ids=self.input_ids if hasattr(self, "input_ids") else "ids")

        def decode(self, ids, **kwargs):
            state["sliced"] = ids
            return '{"items":[]}'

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
    result = LocalModel(RuntimeConfig(str(tmp_path), backend="transformers")).generate("meal")
    assert result.text == '{"items":[]}'
    assert state["generation"]["do_sample"] is False
    assert state["sliced"] == "new tokens"
    assert result.peak_mlx_bytes is None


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
        evaluation, "evaluate_file", lambda *args: {"counts": {"correct": 1}, "rates": {}}
    )
    main(["evaluate", "--model", str(tmp_path), "--output", str(tmp_path / "eval")])
    assert json.loads(capsys.readouterr().out)["counts"]["correct"] == 1
    monkeypatch.setattr(app, "launch", lambda service, port: called.update(port=port))
    main(["serve", "--model", str(tmp_path), "--port", "7899"])
    assert called["port"] == 7899
