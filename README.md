# Calorie Counter AI

Describe a meal in text to estimate its calories. Qwen3 extracts the foods, quantities and units. Python checks the extraction, matches foods to a bundled USDA catalog and calculates the estimate. The browser interface and API use the same service.

```mermaid
flowchart LR
  A[You describe a meal.] --> B[Qwen extracts foods and amounts.]
  B --> C[Python checks the extraction and catalog matches.]
  C --> D[The app shows estimates and uncounted foods.]
```

For example, `150 g cooked white rice and 100 g roasted chicken breast` returned **360.0 kcal** in local and cloud checks. The catalog contains 124 USDA records. Unsupported foods remain uncounted, and the model can miss foods or extract wrong amounts. Review the returned items before using an estimate.

## Results and limits

The project uses `Qwen/Qwen3-4B-Instruct-2507` with a LoRA adapter trained on an Apple Silicon Mac. Training completed 100 updates. Validation selected the adapter saved after update 74.

| Measure | Base model | Selected LoRA |
| --- | ---: | ---: |
| Complete food, quantity and unit extraction | 12/27 | 19/27 |
| Strict application correctness | 14/29 | 21/29 |

The frozen evaluation has 27 valid inputs and two invalid inputs. Both runs used the original ten-food catalog. These scores measure exact expected behavior on a small, assistant-authored set. They do not measure calorie accuracy for arbitrary meals. The expanded catalog has passed source and calculation checks, and selected live requests matched their expected outcomes. These checks do not cover every food or replace the frozen evaluation. [Measured results](docs/results.md) include raw outputs, field scores and failures.

Later live requests exposed invented portions and a milk quantity changed from 200 g to 20 g. An amount guard rejects claims it cannot match beside the food in the input and withholds the total. It does not repair model output or catch every omitted food. Banana and egg extraction failures remain. See [known issues](docs/known-issues.md). [Errors, changes and tradeoffs](docs/iterations.md) explains the model failures, validation changes and conversation-layout pivots.

The selected merged model ran on a Linux NVIDIA L4. Remote browser, Gradio client and raw HTTP checks reached a temporary HTTPS endpoint. That test ended on December 21, 2026, at 07:35 UTC. The endpoint is offline. See [Linux and temporary remote access](#linux-and-temporary-remote-access) for the deployment procedure.

The [design rationale](docs/decisions.md) explains the architecture and its tradeoffs. The [technical overview](docs/presentation.md) summarizes the application, evaluation and deployment evidence.

## Local setup

Use Python 3.14 and [uv](https://docs.astral.sh/uv/) on an Apple Silicon Mac. From the repository directory:

```sh
uv sync --frozen --extra mlx --group dev
uv run hf download Qwen/Qwen3-4B-Instruct-2507 \
  --revision cdbee75f17c01a7cc42f958dc650907174af0554
```

The download command prints the local model directory. Assign that path before running commands that use `MODEL_PATH`:

```sh
export MODEL_PATH="/path/printed/by/hf"
uv run calorie-counter serve --model "$MODEL_PATH" --adapter artifacts/lora
```

The pinned base weights stay outside the repository. The selected 7.35 MB adapter is in `artifacts/lora`. Inference loads local files without downloading missing models or executing remote model code.

After setup, double-click [run-local.command](run-local.command) in Finder to start the app with the cached model. If Finder does not open it, run:

```sh
zsh ./run-local.command
# To use a different local model directory:
zsh ./run-local.command "/path/to/model-directory"
```

The launcher checks the locked environment and reuses a matching app on port 7860. It prints the download command if the model is missing. Keep its Terminal window open; press Control-C to stop a server started there.

Open `http://127.0.0.1:7860`, type a meal in **Message** and choose **Send**. Use the same box for follow-up answers and corrections. Try `500 g chicken breast`, answer `roasted`, then send `Actually, grilled`. The **Current meal** summary shows the updated description. A food-specific correction keeps the other foods. Send `replace meal with` followed by a description to replace everything, or `start over` to clear it.

The default server binds to localhost with sharing disabled. It loads one model on the first request and reuses it. A lock allows one generation at a time. Both backends use greedy decoding with a default limit of 512 generated tokens.

## Foods and incomplete results

The catalog contains 124 USDA records. The original ten foods and their 30 checked portions remain unchanged. The expanded selection includes beef and pork cuts, chicken, turkey, seafood, tofu, legumes, fruits, vegetables, rice, pasta, other grains, dairy, nuts and fats. [Food coverage](docs/food-coverage.md) gives examples and preparation requirements. Each record retains its FoodData Central ID, exact description, energy record ID and calories per 100 g. No live nutrition API is connected.

Use grams or kilograms for a listed food. Only the original ten foods have checked non-mass portions, such as a cup of cooked white rice, a medium banana, a large hard-boiled egg, a slice of whole-wheat bread and a tablespoon of peanut butter. The additions require grams or kilograms. The app asks for preparation and supported measures when details are missing. A cup of roasted chicken breast requires the source's chopped-or-diced measure.

Catalog support does not guarantee correct extraction. `1 cup cooked white rice` returned 205.4 kcal using a checked 158 g portion. Medium banana and large hard-boiled egg requests failed extraction.

Specify food identity as well as amount. `raw 90% lean ground beef` and `pan-browned 90% lean ground beef crumbles` select different records. Bare `ground beef` needs preparation and fat percentage. `raw chicken breast` uses the skinless, boneless, meat-only record; the conversation asks how plain `chicken breast` was prepared. The `/analyze` API can use a labeled raw-weight assumption when preparation is unstated. Bare `pasta` needs dry or cooked status. Chicken breast records include raw, roasted, grilled, stewed, braised, fried and rotisserie meat only. The screen lists these choices when explicitly cooked chicken needs a cooking method. Skin, breading and sauce need separate matching records. The model misread `braised chicken breast` in a live check, so catalog support alone does not guarantee a successful request.

The exact aliases `cooked pasta`, `cooked spaghetti`, `boiled pasta` and `boiled spaghetti` use a generic enriched, no-added-salt average. The estimate does not identify a recipe, brand or salt content. Whole-wheat, protein-fortified, sauced, raw and dry phrases cannot inherit that record.

Unknown foods, unsupported portions and missing amounts remain uncounted. Examples include raw rice, plain `rice`, chicken broth, a generic `serving` and an unsized banana. Adding grams cannot make an unsupported food available.

| Result | API behavior |
| --- | --- |
| All extracted items can be counted. | `total_kcal` contains the estimate. |
| Some extracted items cannot be counted. | `total_kcal` is `null`. `known_subtotal_kcal` includes only counted items, with a reason for each exclusion. |
| Model output fails validation. | The service returns `model_error`, retains available raw output and withholds the total. |
| Input is empty or exceeds 1200 characters. | The service returns `input_error` without calling the model. |

If no items were counted, the headline says **No foods could be counted** and points to the reasons. If some were counted, it shows their subtotal. A tiny counted amount can round to `0.0`, so check the item fields before interpreting zero. A complete result means all extracted items were counted, but the model may have omitted food from the input.

Python uses decimal arithmetic and rounds calories to one decimal after summing unrounded item values. Generic USDA values estimate a meal's energy; they cannot measure the specific food on a plate.

## Verify the catalog source

Supply the downloaded April 2018 SR Legacy ZIP. The checker verifies its pinned SHA-256, exact food descriptions, nutrient 1008 in KCAL, energy record IDs and values, and included portions against the archive tables. It never downloads data.

```sh
python3 scripts/verify_catalog_source.py --archive /path/to/sr-legacy-2018-04.zip
# To check a candidate catalog:
python3 scripts/verify_catalog_source.py --archive /path/to/sr-legacy-2018-04.zip \
  --catalog src/calorie_counter/resources/catalog.json
```

The command prints JSON and exits nonzero on failure. [The source report](reports/catalog-source-check.json) covers all 124 records and 30 portions. This verifies the source data, without testing model accuracy or a meal's actual composition.

To count catalog records without loading a model:

```sh
python3 -c 'import json; print(len(json.load(open("src/calorie_counter/resources/catalog.json"))["foods"]))'
```

## API

Gradio exposes `/extract` for validated food mentions and raw model output. `/analyze` also returns source records, grams, calorie estimates and reasons for uncounted items. These are named Gradio operations with a POST/event-stream protocol.

```python
from gradio_client import Client

client = Client("http://127.0.0.1:7860")
meal = "150 g cooked white rice and 100 g roasted chicken breast"
extraction = client.predict(meal, api_name="/extract")
analysis = client.predict(meal, api_name="/analyze")
print(analysis)
```

For raw HTTP, submit a request and use the returned event ID to read its result:

```sh
curl -X POST http://127.0.0.1:7860/gradio_api/call/analyze \
  -H 'Content-Type: application/json' \
  -d '{"data":["150 g cooked white rice and 100 g roasted chicken breast"]}'
# Response: {"event_id":"..."}
curl -N http://127.0.0.1:7860/gradio_api/call/analyze/EVENT_ID
```

The completed event contains the JSON result. Validated quantities are decimal strings; raw model quantities are numbers. Model JSON allows up to 20 items with quantities from 0.000001 to 1000000, or `null` for a missing amount.

Responses record generation latency, model-load time and memory separately. [Measured results](docs/results.md) explain those measurements and their limits.

## Data preparation

TASTEset supplies labeled ingredient spans, without calorie labels. The source is pinned to commit `80bb783f521023db9193a90202fa9339afc8f678`. Preparation checks its SHA-256. Keep the MIT notice in `data/licenses/TASTEset-MIT.txt` with derived data.

```sh
mkdir -p data/raw
curl -L https://raw.githubusercontent.com/taisti/TASTEset/80bb783f521023db9193a90202fa9339afc8f678/data/TASTEset.csv \
  -o data/raw/TASTEset.csv
uv run calorie-counter prepare-data --source data/raw/TASTEset.csv
```

Preparation keeps unambiguous ingredient spans and excludes complex or broken lines. Recipe IDs keep related source examples together. Assistant-authored examples have separate meal and portion groups. Preparation removes duplicate inputs across splits and overlap with the frozen evaluation set. It saves chats, source IDs, hashes and an audit. [The preparation report](data/preparation-report.json) records 759 training examples and 105 validation examples.

The 29 cases in `data/heldout.jsonl` cover mixed foods, duplicates, missing amounts, unknown foods, misleading names, unsupported servings and invalid input under the original ten-food catalog. `data/heldout.sha256` records their hash. Keep these cases out of training and checkpoint selection. The saved scores have not been recomputed for the expanded catalog.

## Training

LoRA trains small added weight updates while retaining the base model. The adapter needs the pinned base weights to run. [configs/lora.yaml](configs/lora.yaml) records the unquantized model's settings, including rank 8, the last four layers, batch size 1, seed 42, a 768-token sequence cap and a 100-update limit. The [decision notes](docs/decisions.md) explain the defaults and their tradeoffs.

Run the one-update pilot and check export/load compatibility before the main experiment. Use a fresh output directory for each run. Run heavy processes separately to release model allocations between commands.

```sh
uv run calorie-counter train --model "$MODEL_PATH" \
  --output adapters/pilot --iters 1

uv run python -m mlx_lm fuse --model "$MODEL_PATH" \
  --adapter-path adapters/pilot/best --save-path models/pilot-merged

MLX_DISABLE_COMPILE=1 uv run calorie-counter train --model "$MODEL_PATH" \
  --output adapters/main-uncompiled --config configs/lora.yaml
```

The wrapper records model and data identity, settings and training metrics. It saves the lowest-validation-loss adapter under `best/` and validates the final weights separately. The final save cannot overwrite `best/`. If validation loss never improves, the selected adapter can contain zero updates. Lower loss alone does not establish better extraction. See [training results](docs/results.md#training-and-evaluation).

The initial compiled run failed after four updates with a Metal `Internal Error`. A fresh 100-update run completed with `MLX_DISABLE_COMPILE=1`, preserving the model, precision, data and numeric settings. Validation selected update 74. The failed GPU operation remains unidentified.

Direct use of MLX adapters with PEFT is unverified. If memory runs out, record the failure before changing the model, precision or training environment.

## Evaluation

Compare the base and selected adapter using identical frozen cases, prompt, greedy decoding, precision and a 512-token output cap. Run them in separate processes. Choose serving settings using validation data before viewing final results.

```sh
uv run calorie-counter evaluate --model "$MODEL_PATH" \
  --cases data/heldout.jsonl --output outputs/base.json
uv run calorie-counter evaluate --model "$MODEL_PATH" \
  --adapter adapters/main-uncompiled/best \
  --cases data/heldout.jsonl --output outputs/adapter.json
```

Reports retain every input, expected item, prediction, raw output, failure and application result. They score individual fields and complete meals. Item order does not matter; duplicate counts, extra foods and missing foods do. Rejected invented foods still count against extraction.

Extraction uses the 27 valid inputs, including failures. Application scoring adds two invalid inputs, which must be rejected without generation. Replaying saved outputs through the amount guard preserved these scores without new model calls. [Measured results](docs/results.md) and [decision notes](docs/decisions.md#evaluation-separates-extraction-from-application-behavior) define the full scoring contract.

## Linux and temporary remote access

The selected merged weights ran with Transformers on AWS SageMaker CodeEditor, `ml.g6.xlarge`, with an NVIDIA L4. All 11 transferred files matched the Mac export by size and SHA-256. The model was not retrained for Linux. The cloud test used the original ten-food catalog with the amount guard. The catalog expansions were tested locally. [The cloud report](reports/cloud-verification.json) records artifact identity, package versions, requests and shutdown.

Fuse the selected adapter into full weights on the Mac:

```sh
uv run python -m mlx_lm fuse --model "$MODEL_PATH" \
  --adapter-path artifacts/lora --save-path models/selected-merged
```

Transfer the full directory, including tokenizer, config and license files, to Linux. Check each file's size and SHA-256 against the source. The exported weights occupy about 8.06 GB and stay outside this repository.

On a provisioned Linux host with Python 3.14 and compatible CUDA:

```sh
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python ".[transformers]"
export MERGED_MODEL="/path/to/selected-merged"
.venv/bin/calorie-counter serve --backend transformers --model "$MERGED_MODEL"
```

The backend loads local merged weights at the model's dtype, disables remote code and uses greedy decoding. It cannot load an MLX adapter directly. The cloud test installed project extras without a frozen lockfile. It used Python 3.14.6, Torch 2.16.0+cu132, Transformers 5.27.1 and Gradio 6.34.0. The installation command can resolve different versions.

The CLI disables sharing. The cloud test used this wrapper to create a temporary public HTTPS tunnel:

```sh
.venv/bin/python - <<'PYCODE'
import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["DO_NOT_TRACK"] = "1"

from calorie_counter.app import build_app
from calorie_counter.runtime import LocalModel, RuntimeConfig
from calorie_counter.service import MealService

model = LocalModel(RuntimeConfig(os.environ["MERGED_MODEL"], backend="transformers"))
build_app(MealService(model)).launch(
    server_name="127.0.0.1", server_port=7860, share=True, show_error=True
)
PYCODE
```

Use the printed HTTPS URL for the screen or API and verify an actual remote request. The tunnel has no application login and depends on the process remaining available. It provides temporary demonstration access.

The test stopped at 07:35 UTC on December 21, 2026. Temporary control resources and staging were removed. The model, environment and persistent storage were retained. Remote access requires a running cloud session and a verified URL.

## Checks and implementation status

```sh
uv sync --group dev
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

The lint and test commands do not call a model or network service. Installing dependencies with `uv sync` can use the network. The repository requires 80% source coverage. GitHub Actions run `50746401497` passed the published implementation's 86 tests.

The amount guard and launcher passed 128 local tests with 98.10% coverage, Ruff lint and formatting. [Follow-up checks](reports/guard-software-checks.json) record that evidence. Those changes have no new published CI result. Model, browser and cloud checks are recorded separately in [measured results](docs/results.md).

Saved catalog checks include source verification for 40 records and 30 portions, 184 local tests with 98.13% coverage, and eight selected live requests. These results refer to the recorded source versions. Later UI edits need their own checks. The expanded catalog has no new frozen accuracy score.

## Sources and licenses

- [USDA FoodData Central](https://fdc.nal.usda.gov/) supplies the public-domain SR Legacy April 2018 data. `src/calorie_counter/resources/catalog.json` retains source IDs, descriptions, energy values, portions and the archive hash.
- [TASTEset](https://github.com/taisti/TASTEset/tree/80bb783f521023db9193a90202fa9339afc8f678) supplies ingredient annotations. Its MIT notice is in `data/licenses/`, and `data/source-manifest.json` records the source and hashes.
- [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) supplies the base model. Retain its model card and license notices with exported weights. [Saved checkpoint metadata](docs/model-sources.json) support the model comparison.
- [MLX LM](https://github.com/ml-explore/mlx-lm) supplies Mac training and inference. [Gradio](https://www.gradio.app/) supplies the browser interface and API. The implementation was checked against MLX LM 0.32.2 and Gradio 6.34.0.

The 45-record chicken extension passed 203 local software tests with 98.45% coverage. Selected real model/API checks returned estimates for grilled, fried, stewed and rotisserie chicken. Braised chicken and the oats/milk quantity retained model errors. See the [complete request results](reports/chicken-verification.json).

For plain chicken breast with an explicit gram or kilogram amount and no preparation, the `/analyze` API assumes raw weight and displays **Assumed raw weight** with the estimate. The source is raw skinless, boneless chicken breast meat only. This default does not apply to an unspecified chicken cut, missing amounts or explicitly cooked chicken. Ambiguous extra clauses can also require an explicit preparation. Add a cooking method to use a cooked record. The API preserves the original extracted food and includes an `assumption` field for each item.


The latest food-group expansion contains 124 source-checked records. All 79 additions passed calculation tests. The full local suite passed 709 tests with 98.46% source coverage, plus Ruff lint and formatting. Seven of eight selected live requests matched their expected source record and total; turkey lost a modifier and remained uncounted. These checks are separate from the original frozen evaluation. See [food coverage](docs/food-coverage.md) and [raw live requests](reports/food-groups-live-checks.json).
