# Selected calorie extraction LoRA

This MLX adapter contains learned modifications to Qwen3-4B-Instruct-2507. It requires the exact base revision in `manifest.json`. It cannot run alone and is not a PEFT adapter.

The Qwen team's base model uses Apache-2.0. Its license is retained in `BASE-MODEL-LICENSE.txt`. The adapter was trained locally for this calorie-extraction project. See `../../reports/training.json` and the frozen before/after reports for settings and limits.

Download the base as described in the main README, then load these adapter tensors:

```sh
uv run calorie-counter serve --model "$MODEL_PATH" --adapter artifacts/lora
```

The configuration's local paths were normalized for portability. Tensor bytes are unchanged and checksummed. This artifact does not establish remote deployment or general nutrition accuracy.
