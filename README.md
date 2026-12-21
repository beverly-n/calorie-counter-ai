# Meal calorie experiment

Describe a meal in text. A Qwen model extracts foods, quantities and units. Python matches exact food aliases to a small USDA catalog and calculates estimated calories. The screen and programmatic API use the same service.

I trained Qwen3-4B-Instruct-2507 on my Mac and chose LoRA to learn how small training updates affect a model. I used the model to extract foods and amounts and Python to calculate calories so I could understand each step and trace mistakes. The assistant chose USDA, MLX, Gradio, the ten-food catalog and the experiment settings.

```mermaid
flowchart LR
  A[You describe a meal.] --> B[Qwen extracts foods and amounts.]
  B --> C[Python checks food identity and portions.]
  C --> D[The screen shows estimates and uncounted foods.]
```

The model is responsible for extraction. The calculator never substitutes a keyword parser or another model when extraction fails.

Read [the decision matrices](docs/decisions.md) for model and stack alternatives, benefits, and limits. The [15-minute presentation outline](docs/presentation.md) connects the architecture, evaluation, live requests, and deployment status. [Official checkpoint metadata](docs/model-sources.json) support the model footprint comparison.

The local 100-update LoRA experiment finished. Strict complete extraction improved from 12/27 to 19/27 on the small frozen set. Real browser/API checks also found wrong quantities and failed banana extraction. Read [measured results](docs/results.md) and [open issues](docs/known-issues.md) before using estimates. The default app serves localhost. A temporary Linux cloud deployment passed remote browser and API checks on December 21, 2026, then stopped. See [Linux deployment](#linux-deployment) for the tested source and access status.

## Local setup

Use Python 3.14 and [uv](https://docs.astral.sh/uv/). On an Apple Silicon Mac:

```sh
uv sync --extra mlx --group dev
```

The selected base is `Qwen/Qwen3-4B-Instruct-2507`, pinned to revision `cdbee75f17c01a7cc42f958dc650907174af0554`. Download the original unquantized snapshot explicitly, outside the repository:

```sh
uv run hf download Qwen/Qwen3-4B-Instruct-2507 \
  --revision cdbee75f17c01a7cc42f958dc650907174af0554
```

Use the local snapshot directory printed by that command as `MODEL_PATH`. Base weights stay outside this repository. The selected 7.35 MB LoRA is in `artifacts/lora`. Local inference does not download missing models or run remote code.

```sh
uv run calorie-counter serve --model "$MODEL_PATH" --adapter artifacts/lora
```

Open `http://127.0.0.1:7860`. The server binds only to localhost and disables Gradio sharing. One process lazily loads one model and optional adapter. A lock serializes generation.

Try `100 g cooked white rice and 150 g roasted chicken breast`. The selected adapter returned `377.5` kcal in the saved local API checks. Review the extracted amounts; a different meal can still fail.

## Foods and incomplete results

The bundled catalog contains dry oats, cooked enriched long-grain white rice, roasted chicken breast meat, whole milk, plain whole-milk yogurt, raw apple with skin, raw banana, hard-boiled egg, commercial whole-wheat bread and salted smooth peanut butter. Each record retains its FDC ID, exact source description, energy record and inspected source portion IDs.

Use grams or kilograms first. Food-specific measures include a medium banana, a large hard-boiled egg, a slice of whole-wheat bread and a tablespoon of salted smooth peanut butter. Read the screen's catalog for the complete list. A generic `serving`, an unsized banana, raw rice, plain `rice`, chicken broth and unknown foods stay uncounted. A cup of roasted chicken breast requires the source's chopped-or-diced measure. No quantity means no assumed serving.

Complete meals have `total_kcal`. Incomplete meals have `total_kcal: null` and a labeled `known_subtotal_kcal` that excludes uncounted items. Every excluded item has a reason. Missing or malformed model output produces `model_error`, with the original output retained when available. Empty input and input over 1200 characters produce `input_error`. Model JSON permits up to 20 items; quantities must be numbers between 0.000001 and 1000000 or null.

Python uses decimal arithmetic and rounds displayed calories to one decimal only after summing unrounded item energy. Generic USDA values estimate energy; they do not measure a specific meal. Extraction can still omit modifiers or foods. Review every returned item.

## API

Gradio exposes named `/extract` and `/analyze` operations. These names are not HTTP GET routes. Use the Gradio client or its POST/event-stream protocol.

```python
from gradio_client import Client

client = Client("http://127.0.0.1:7860")
extraction = client.predict("100 g banana", api_name="/extract")
analysis = client.predict("100 g banana", api_name="/analyze")
print(analysis)
```

A raw request submits a call, then reads its result using the returned event ID:

```sh
curl -X POST http://127.0.0.1:7860/gradio_api/call/analyze \
  -H 'Content-Type: application/json' \
  -d '{"data":["100 g banana"]}'
# Response: {"event_id":"..."}
curl -N http://127.0.0.1:7860/gradio_api/call/analyze/EVENT_ID
```

The completed event contains a JSON result. `/extract` returns the validated mentions and raw model output. `/analyze` also returns source records, grams, estimated calories and uncounted reasons. Quantities in validated API results are decimal strings; quantities in the model's raw JSON are numbers. Latency, model-load time, MLX peak allocation and process peak RSS are recorded separately.

## Data preparation

TASTEset supplies ingredient spans, not calorie labels. The pinned source is MIT licensed at commit `80bb783f521023db9193a90202fa9339afc8f678`. Its SHA-256 is checked before selection. Keep its license in `data/licenses/TASTEset-MIT.txt` with derived material.

```sh
mkdir -p data/raw
curl -L https://raw.githubusercontent.com/taisti/TASTEset/80bb783f521023db9193a90202fa9339afc8f678/data/TASTEset.csv \
  -o data/raw/TASTEset.csv
uv run calorie-counter prepare-data --source data/raw/TASTEset.csv
```

Selection accepts only matching spans, one unambiguous quantity, at most one unit, one food and no unannotated content. Broken recipes and complex lines are excluded rather than repaired. Recipe IDs group source examples before variants are produced. Assistant-authored grams-first examples have their own meal/portion groups. Preparation removes normalized duplicate inputs across partitions and any frozen meal overlap, then writes chats, source IDs, hashes and an audit.

`data/preparation-report.json` records the checked preparation run. The selected data has 759 training and 105 validation examples after filtering. The 29 cases in `data/heldout.jsonl` are a separate, frozen final evaluation set. `data/heldout.sha256` records their hash. They include mixed foods, duplicates, missing quantities, unknown foods, misleading names, unsupported servings and invalid input. Do not train on them or use them to choose a checkpoint. Small, assistant-authored tests do not establish general nutrition accuracy.

## Training

First verify base export/load and a one-update adapter-fusion pilot. A successful local MLX load alone does not prove Linux Transformers compatibility. Run each heavy process separately so model allocations are released between commands.

The default configuration uses original unquantized weights, ordinary LoRA, rank 8, the last 4 layers, scale 16, dropout 0, batch 1, seed 42, Adam learning rate 0.0001, gradient checkpointing, at most 100 updates and 768-token sequences. These are assistant-selected settings. Prompt masking trains only assistant output. A preflight rejects sequences longer than the cap rather than silently truncating them. No telemetry reporter is enabled.

```sh
# Pilot. Use a fresh directory for every run.
uv run calorie-counter train --model "$MODEL_PATH" \
  --output adapters/pilot --iters 1

# Fuse the selected pilot adapter into full weights.
uv run python -m mlx_lm fuse --model "$MODEL_PATH" \
  --adapter-path adapters/pilot/best --save-path models/pilot-merged

# Main experiment. Use a fresh output directory.
MLX_DISABLE_COMPILE=1 uv run calorie-counter train --model "$MODEL_PATH" \
  --output adapters/main-uncompiled --config configs/lora.yaml
```

`train` calls the installed `mlx_lm.lora.train_model` API. It records exact package versions, base revision, dtype, model configuration hash, data hashes, sequence lengths, training metrics and validation losses. The small callback saves `best/adapters.safetensors` at the lowest validation loss. MLX validates before a numbered update, so the callback records completed updates; the final post-update weights receive a separate validation pass. The final save never overwrites `best`. The selected checkpoint can be the zero-update adapter if training fails to improve validation loss. This does not claim improved meal accuracy.

The initial compiled main run failed with a Metal `Internal Error` after four completed updates. A separate five-update probe and fresh 100-update run passed with the supported `MLX_DISABLE_COMPILE=1` runtime setting. The main experiment preserved the model, precision, data and numeric config. Validation selected update 74. The exact failing GPU operation was not identified; the workaround does not prove a compiler defect. Do not use the failed run's zero-update checkpoint as a trained result.

`configs/lora.yaml` is JSON-compatible YAML and also supplies the same experiment settings to the standard MLX command:

```sh
uv run python -m mlx_lm lora --model "$MODEL_PATH" --train \
  --data data/prepared --config configs/lora.yaml --adapter-path adapters/manual
```

That standard command saves its final adapter and numbered checkpoints. It does not perform this repository's separate best-validation selection. MLX adapters are not claimed to be PEFT-compatible. If ordinary LoRA exceeds available memory, record the failure before changing precision, model, representation or training location.

## Evaluation

Use identical frozen cases, prompt, greedy decoding, precision and 512-token cap for both conditions. Run base and adapter in separate processes. Select serving conditions using validation data before viewing these final results.

```sh
uv run calorie-counter evaluate --model "$MODEL_PATH" \
  --cases data/heldout.jsonl --output outputs/base.json
uv run calorie-counter evaluate --model "$MODEL_PATH" \
  --adapter adapters/main-uncompiled/best --cases data/heldout.jsonl --output outputs/adapter.json

# Serve the selected adapter after review.
uv run calorie-counter serve --model "$MODEL_PATH" --adapter adapters/main-uncompiled/best
```

Each report retains every input, expected item, schema-valid predicted item, raw output, failure and application result. Scores include food/quantity/unit recall, food precision, complete extraction correctness, application correctness, item counts, false positives and missed items, with numerators and denominators. Food, food-plus-quantity and food-plus-unit multisets are matched independently, without item order and with duplicate counts preserved. Quantity and unit credit require the correct literal food. Complete extraction compares the full food/quantity/unit multiset, so an extra or missing item makes it incorrect.

Model extraction scores use the 27 valid-input cases, including generation failures. Application correctness uses all 29 cases. Invalid input earns application credit only when the service returns `input_error` without model generation. Schema-valid invented foods count as predictions and false positives even though the app rejects them and calculates no calories. `parse_failure` counts invalid JSON or schema; `grounding_failure` counts schema-valid outputs containing food absent from the input. The report keeps scored predictions separate from the app's accepted items and calorie result.

Generation latency excludes the first model load. MLX peak allocation includes the model; process RSS is a lifetime high-water mark, not an isolated request's memory increment. Compare correctness separately from resource measurements. Test results with stub models verify application behavior and do not measure Qwen's accuracy.

## Linux deployment

The selected merged model ran with Transformers on an NVIDIA L4 in AWS SageMaker CodeEditor `ml.g6.xlarge`. All 11 model files matched the Mac export by size and SHA-256. A remote browser, Gradio client and raw HTTP calls reached the temporary HTTPS endpoint. The test used the published base commit plus a locally retained amount guard. The guard code is awaiting publication. The process stopped at 07:35 UTC on December 21, 2026, and its URL is offline. The [cloud report](reports/cloud-verification.json) identifies the tested source, model files, requests and shutdown.

To run the exported model on Linux, fuse full weights on the Mac and transfer the merged model directory to the host. Install the Transformers dependencies with `uv sync --extra transformers`. Launch the server in an environment whose HTTP proxy exposes localhost.

```sh
uv run calorie-counter serve --backend transformers --model /path/to/merged-model
```

The Transformers backend loads local merged weights at their original dtype and uses greedy decoding. Keep the serving model fixed per process. The cloud test enabled a temporary public Gradio tunnel through a separate wrapper. Another remote demonstration needs a running session and a newly verified URL. The model, environment and persistent storage were retained after shutdown.

## Checks and implementation status

```sh
uv sync --group dev
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

The lint and test commands run without model weights, MLX or Torch. Installing dependencies can use the network. Source coverage must reach 80%. GitHub Actions passed for commit `54cc274dd6849813ef3f325a3bf670d094fb7927` in run `50758431261`. The original implementation also passed run `50746401497` with 86 tests. Saved local checks recorded 98.04% coverage. The [results](docs/results.md) cover training, frozen evaluation, browser/API checks and Linux execution.

Gradio supplies the screen and named API calls. MLX trains and serves the base/adapter on the Mac. A checked USDA catalog supplies reproducible estimates. The tradeoffs are limited food coverage, a Mac-specific training runtime and temporary cloud access. The decision matrices document alternatives.

## Sources and licenses

- [USDA FoodData Central](https://fdc.nal.usda.gov/). The catalog comes from the public-domain SR Legacy April 2018 download. `src/calorie_counter/resources/catalog.json` retains exact IDs, descriptions, energy values, portions and archive hash.
- [TASTEset](https://github.com/taisti/TASTEset/tree/80bb783f521023db9193a90202fa9339afc8f678). MIT notice is preserved in `data/licenses/`. `data/source-manifest.json` identifies the inspected source and hashes.
- [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507). The base model's model card and license govern downloaded weights. Retain their notices with exported weights.
- [MLX LM](https://github.com/ml-explore/mlx-lm) and [Gradio](https://www.gradio.app/). The implementation was checked against installed MLX LM 0.32.2 and Gradio 6.34.0 APIs.
