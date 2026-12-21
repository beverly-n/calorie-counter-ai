import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

from calorie_counter.data import digest, read_jsonl
from calorie_counter.runtime import BASE_MODEL, BASE_REVISION, package_versions


def training_config(
    config_path: Path, model: Path, data: Path, output: Path, iters: int | None = None
) -> dict:
    # JSON is a YAML subset, so this file also works with the installed MLX CLI.
    config = json.loads(config_path.read_text())
    config.update(
        model=str(model.resolve()),
        data=str(data.resolve()),
        adapter_path=str(output.resolve()),
        train=True,
        test=False,
        trust_remote_code=False,
        report_to=None,
    )
    if iters is not None:
        config["iters"] = iters
    if type(config["iters"]) is not int or config["iters"] < 1:
        raise ValueError("Use a positive integer number of updates.")
    if config["fine_tune_type"] != "lora" or config["batch_size"] != 1:
        raise ValueError("The experiment requires ordinary LoRA with batch size 1.")
    for filename in ("train.jsonl", "valid.jsonl", "manifest.json"):
        if not (data / filename).is_file():
            raise ValueError(f"Missing prepared dataset file {filename}.")
    model_config = json.loads((model / "config.json").read_text())
    if model_config.get("quantization") or model_config.get("quantization_config"):
        raise ValueError(
            "The selected experiment requires unquantized weights. Report memory failure "
            "before changing representation."
        )
    return config


class ValidationRecorder:
    """MLX reports validation before an update; callback iteration is completed updates."""

    def __init__(self, model, output: Path, save_weights):
        self.model = model
        self.output = output
        self.save_weights = save_weights
        self.best_loss = math.inf
        self.best_iteration = None
        self.log = output / "metrics.jsonl"

    def _append(self, record: dict):
        with self.log.open("a") as handle:
            handle.write(json.dumps(record) + "\n")

    def on_train_loss_report(self, info: dict):
        self._append({"kind": "train"} | info)

    def on_val_loss_report(self, info: dict):
        self._append({"kind": "validation", "completed_updates": info["iteration"]} | info)
        if math.isfinite(info["val_loss"]) and info["val_loss"] < self.best_loss:
            best = self.output / "best"
            best.mkdir(exist_ok=True)
            self.save_weights(self.model, best / "adapters.safetensors")
            shutil.copyfile(self.output / "adapter_config.json", best / "adapter_config.json")
            self.best_loss = info["val_loss"]
            self.best_iteration = info["iteration"]
            (best / "selection.json").write_text(
                json.dumps(
                    {
                        "criterion": "lowest validation cross-entropy; final cases never used",
                        "completed_updates": self.best_iteration,
                        "validation_loss": self.best_loss,
                    },
                    indent=2,
                )
                + "\n"
            )


def train(
    model_path: Path, data: Path, output: Path, config_path: Path, iters: int | None = None
) -> dict:
    config = training_config(config_path, model_path, data, output, iters)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty output directory to preserve the preceding run.")
    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_flatten
    from mlx_lm.lora import CONFIG_DEFAULTS, train_model
    from mlx_lm.tuner.datasets import CacheDataset, load_dataset
    from mlx_lm.tuner.trainer import evaluate
    from mlx_lm.utils import load

    args = SimpleNamespace(**(CONFIG_DEFAULTS | config))
    np.random.seed(args.seed)
    model, tokenizer = load(args.model, trust_remote_code=False)
    length_summary = {}
    for split in ("train", "valid"):
        lengths = [
            len(tokenizer.apply_chat_template(row["messages"], return_dict=False))
            for row in read_jsonl(data / f"{split}.jsonl")
        ]
        if not lengths or max(lengths) > args.max_seq_length:
            raise ValueError(
                f"{split} sequence exceeds {args.max_seq_length} tokens. "
                "Inspect lengths and revise the recorded setting before training."
            )
        length_summary[split] = {"examples": len(lengths), "min": min(lengths), "max": max(lengths)}
    train_set, valid_set, _ = load_dataset(args, tokenizer)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "model_path": str(model_path.resolve()),
        "model_config_sha256": digest(model_path / "config.json"),
        "model_dtype": json.loads((model_path / "config.json").read_text()).get(
            "dtype", json.loads((model_path / "config.json").read_text()).get("torch_dtype")
        ),
        "config": config,
        "packages": package_versions(),
        "sequence_lengths": length_summary,
        "data_manifest": json.loads((data / "manifest.json").read_text()),
    }
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def save_weights(model, path):
        mx.save_safetensors(str(path), dict(tree_flatten(model.trainable_parameters())))

    recorder = ValidationRecorder(model, output, save_weights)
    train_model(args, model, train_set, valid_set, training_callback=recorder)
    final_loss = evaluate(
        model,
        CacheDataset(valid_set),
        args.batch_size,
        args.val_batches,
        max_seq_length=args.max_seq_length,
    )
    recorder.on_val_loss_report({"iteration": args.iters, "val_loss": final_loss})
    if recorder.best_iteration is None:
        raise RuntimeError("No finite validation loss was measured; no best adapter selected.")
    manifest["selected_completed_updates"] = recorder.best_iteration
    manifest["selected_validation_loss"] = recorder.best_loss
    manifest["adapter_sha256"] = digest(output / "best" / "adapters.safetensors")
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
