# Selected calorie extraction LoRA

This MLX adapter contains learned modifications to Qwen3-4B-Instruct-2507. It requires the exact base revision recorded in `manifest.json`; it is not a standalone model or a PEFT adapter.

The base model is by the Qwen team and uses Apache-2.0. Its license is retained in `BASE-MODEL-LICENSE.txt`. The adapter was trained locally for this calorie-extraction project. See `../../reports/training.json` and the frozen before/after reports for settings and limits.

After downloading the base according to the main README, load these exact adapter tensors with:

```sh
uv run calorie-counter serve --model "$MODEL_PATH" --adapter artifacts/lora
```

The configuration's local paths were normalized for portability; tensor bytes are unchanged and checksummed. This artifact does not establish remote deployment or general nutrition accuracy.
