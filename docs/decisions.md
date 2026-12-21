# Why this calorie app uses this design

Qwen extracts foods, quantities, and units from meal text. Python validates the output, matches food records, converts portions, and calculates estimated energy. Keeping these steps separate helps locate mistakes.

The December 21, 2026 experiment completed 100 training updates and frozen before/after evaluation. The merged model passed Linux GPU and temporary remote-access checks. The cloud process stopped after that test. [Results](results.md) retain the gains, regressions, and wrong quantities. See the [README](../README.md) for setup.

## System design

| Component | Implementation | Benefit and limit |
| --- | --- | --- |
| Extraction | `Qwen/Qwen3-4B-Instruct-2507` returns foods, quantities and units. | Handles meal language, but can omit foods or change amounts. |
| Calculation | Python validates fields and calculates from saved USDA records. | Separates extraction errors from arithmetic and source matching. |
| Training | LoRA on Apple Silicon with MLX. | Limits trainable weights; the adapter requires its base model. |
| Missing amounts | Use checked food-specific portions or request clarification. | Avoids unsupported portion guesses; some foods remain uncounted. |
| Evaluation | Score individual fields, complete extraction and application behavior. | Distinguishes error types; small test sets limit broader conclusions. |
| Access | Browser interface and API, with local serving and a completed temporary cloud test. | Supports interactive and programmatic requests; the tested public endpoint is offline. |

## The request passes through four checks

| Stage | Action and purpose | Limitation |
| --- | --- | --- |
| Extract | Qwen returns literal food phrases, quantities, and units as JSON. The model handles language. | It can omit food, lose modifiers, or change quantities. |
| Validate | Python checks structure, literal food text, and amounts and units beside each food occurrence. It rejects malformed output, invented food, and observed unsupported amounts. | Conservative checks can reject valid complex wording. They do not detect every omitted food. |
| Match and convert | Exact aliases select a record. Grams or a checked food-specific portion establish weight. Raw and cooked foods remain distinct. | Reasonable unlisted phrases and unsupported foods remain uncounted. |
| Calculate | Python multiplies grams by source energy per 100 g and reports counted and uncounted items. | Generic source values and uncertain food identity limit the estimate. |

A rules-only extractor avoids training and handles fixed phrases predictably. Language variation needs more rules; this alternative was not evaluated on the meal task. Direct model calorie predictions avoid catalog work but make source values, portions, and arithmetic harder to inspect. The service has no substitute parser after extraction fails.

## Why Qwen3 4B is the starting model

A parameter is a learned model number. BF16 is the weight precision in the saved official Hub metadata, checked December 21, 2026. The table describes original checkpoint files, not local Ollama models. GB means decimal gigabytes. Weight size does not measure total memory, request time, or meal accuracy.

| Candidate | Parameters | Approximate BF16 weight/index size | Original access and license | Practical benefit | Cost and appropriate role |
| --- | ---: | ---: | --- | --- | --- |
| [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) | 0.362 billion | 0.72 GB | Ungated, Apache-2.0 | Smallest weight footprint here. | Meal behavior unknown. Alternative if resources are limited. |
| [Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) | 1.236 billion | 2.47 GB | Gated, Llama 3.2 Community License | Smaller Llama alternative. | Meal accuracy is unmeasured. Access and training compatibility need checks. |
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | 1.544 billion | 3.09 GB | Ungated, Apache-2.0 | Smaller Qwen alternative; its card discusses structured output. | Meal accuracy is unmeasured. JSON claims do not prove correct portions. |
| [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | 3.213 billion | 6.43 GB | Gated, Llama 3.2 Community License | Three-billion-parameter Llama alternative. | Ollama weights are not automatically an MLX training artifact. Optional serving comparison. |
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | 4.022 billion | 8.05 GB | Ungated, Apache-2.0 | Selected instruction model with direct, non-thinking responses. Saved metadata showed substantial download activity. | Larger weights than the smaller candidates. Task quality and training benefit need experimental evidence. |
| [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | 7.616 billion | 15.23 GB | Ungated, Apache-2.0 | Larger Qwen alternative. | Largest weight footprint here. Food-extraction accuracy is unmeasured. |

Qwen3 is pinned to revision `cdbee75f17c01a7cc42f958dc650907174af0554` so upstream changes cannot silently change the experiment. Run reports record actual dtype and package versions. [Official metadata](model-sources.json) retain source URLs, revisions, parameter counts, weight bytes, and access/license fields for all six candidates.

These facts support a feasible starting experiment, not a model ranking. Results on other tasks do not establish meal-extraction accuracy. Model selection must remain separate from frozen final cases.

## Data supports two different jobs

Nutrition records supply energy values. Extraction examples teach foods and amounts. TASTEset ingredient annotations have no calorie labels.

| Choice | Default and benefit | Alternative and tradeoff |
| --- | --- | --- |
| Nutrition | The bundled USDA SR Legacy April 2018 snapshot retains FDC IDs, exact descriptions, energy record IDs and values, and checked source portions. Expected calculations are inspectable. | Open Food Facts or manufacturer labels support specific products. Live lookup adds coverage, identity checks, network failures, and changing responses. USDA values are historical and generic. |
| Food coverage | The historical 45-record evaluation snapshot retains the ten original records and adds 35 food and preparation records. [Food coverage](food-coverage.md) describes the expanded catalog. | Unlisted identities remain unsupported. Additions require grams or kilograms. Source checks do not establish model extraction. |
| Storage | Bundled JSON is readable and versioned. | SQLite supports indexed queries and persistent edits but adds setup for this small read-only catalog. JSON changes need a checked snapshot. |
| Extraction examples | Filtered TASTEset lines and assistant-authored meals with gram amounts cover ingredient text and the app's input style. | Manual meals fit the app but take labeling work. Generated examples add variety and need independent checks. Both source and authored labels can contain errors. |
| Source handling | Pin TASTEset commit `80bb783f521023db9193a90202fa9339afc8f678`, verify its hash, retain its MIT notice, and reject broken spans or complex or ambiguous lines. | Repairing rows retains data but adds judgment and label risk. Filtering reduces variety. |
| Splits | Group recipes before variants and keep authored meal/portion groups together. Remove normalized input overlap and frozen-case overlap. | Random row splits can share duplicates or variants across splits. Recipe grouping alone misses repeated ingredient text. |

Preparation produced 759 training and 105 validation examples. The 29 frozen final cases used the original ten-food catalog. The longer-training comparison reports the original cases and 40 additional probes with their separate ten-record and 45-record catalogs. The small, assistant-authored set cannot establish broad nutrition accuracy. Hashes, source IDs, and the preparation audit permit inspection without proving every label correct.

A local snapshot avoids request-time network failures, credentials, changing responses, and search-result identity selection. Each addition costs source review and leaves coverage finite. `Catalog`, `Food`, `Portion`, and `MealResult` retain lookup and calculation. The expansion needed no provider layer or matcher change.

The [source checker](../README.md#verify-the-catalog-source) pins a supplied archive's SHA-256, then checks IDs, descriptions, energy values, and included portions. See its [report](../reports/catalog-source-check.json). An earlier 30-record expansion passed source and calculation checks, and eight selected live requests matched expected outcomes. Those checks describe that recorded source version and do not replace the frozen evaluation.

Food identity rules remain explicit:

- Ground beef needs fat percentage and preparation. `raw chicken breast` selects FDC 171077, skinless, boneless, meat only. The conversation asks how plain `chicken breast` was prepared. The `/analyze` API uses a labeled raw-weight assumption when the original input has no preparation.
- Bare pasta selects neither dry nor cooked pasta. Exact aliases `cooked pasta`, `cooked spaghetti`, `boiled pasta`, and `boiled spaghetti` use FDC 169737, a generic cooked-pasta average. The source description remains visible. This approximation does not establish recipe, brand, or salt precision.
- Whole-wheat, protein, sauce, raw, and dry modifiers do not inherit the generic cooked-pasta record. Like the cooked-rice alias, these aliases accept ordinary wording with a disclosed approximation.

RAG means retrieval-augmented generation. It gives a model retrieved material before generation. This app passes exact catalog values directly to calculation code. RAG would add model-dependent interpretation to evaluate without resolving the arithmetic task. Catalog expansion neither retrains the model nor establishes new model accuracy.

## Portions and arithmetic remain explicit

For each counted item, `kcal = grams × source_kcal_per_100g / 100`. Decimal arithmetic preserves base-ten values. Code sums unrounded energy, then displays one decimal with half-up rounding. Rounded item values can differ slightly from the displayed sum. Decimal arithmetic cannot make generic nutrition values exact.

Binary floating point fits JSON numbers but can differ at rounding boundaries. Decimal needs explicit conversion and display rules. Fuzzy or embedding matching accepts more wording but needs checks against selecting another food or preparation. Exact aliases trade coverage for inspectable matching.

Listed foods accept grams and kilograms. Other units need a matching source portion, such as a cup of cooked white rice or medium banana. The actual cup request worked; medium-banana and large-egg requests failed. A generic serving, unsized banana, plain rice, raw rice, or chicken broth cannot inherit another record's weight or value.

Incomplete meals have `total_kcal: null`, a labeled `known_subtotal_kcal`, and a reason for each excluded item. Unsupported foods remain uncounted even with grams. If every calorie field is null, the headline says no foods could be counted. Otherwise it shows the known subtotal, including counted amounts that round to `0.0`. Uncounted food does not have zero calories. A `complete` response means all returned items were counted; it does not prove the model found every food.

## Training is a bounded experiment

LoRA, or low-rank adaptation, trains small added weight updates while retaining the base model. The adapter needs its base model.

| Choice | Default and benefit | Alternative and tradeoff |
| --- | --- | --- |
| Runtime | MLX LM trains and serves on Apple silicon. | PyTorch with PEFT supports a broad ecosystem. CUDA/Unsloth is not a drop-in Mac workflow. |
| Base representation | Original unquantized checkpoint with ordinary LoRA. | Quantized LoRA reduces precision and can reduce memory but changes the experiment and needs quality checks. Full fine-tuning adds training state for all weights. Prompting avoids training but does not measure adaptation benefits. |
| Formatting | Data and requests share the chat template and system prompt. Prompt masking trains assistant output. | Different formats can confound the comparison. |
| Selection | Save the lowest-validation-loss adapter, including a separate final validation pass. | Final-step selection can keep a worse adapter. Training loss can favor memorization. Test-score selection contaminates assessment. |
| Handoff | Fuse full weights for Linux Transformers. The exact export passed Mac CPU and Linux L4 loading and requests. | Mac serving avoids transfer. Direct MLX adapter use in PEFT or Ollama is unverified. Compatibility evidence applies to the recorded artifact and environment. |

Validation loss measures target-token prediction. Lower loss does not establish better meal extraction. Selection can retain the zero-update adapter if training fails to improve validation loss. [configs/lora.yaml](../configs/lora.yaml) records these settings; none is proven optimal.

| Setting | Value | Benefit and tradeoff |
| --- | --- | --- |
| Update budget | At most 100 | Bounds the experiment. Undertraining, overfitting, and uncertain completion time remain possible. |
| LoRA capacity | Rank 8, last 4 layers, scale 16, dropout 0 | Limits trainable updates. More capacity adds work and needs validation. |
| Batch and accumulation | Batch 1, accumulation 1 | Limits initial memory needs. Larger effective batches change memory or update behavior. |
| Optimizer | Adam, learning rate 0.0001 | Defines the step size. Larger rates can damage behavior; smaller rates can learn little within the budget. |
| Sequence cap | 768 tokens | Rejects overlong examples without cutting labels. Longer sequences add work and memory. |
| Gradient checkpointing | Enabled | Reduces saved activation memory by recomputing intermediate values. |
| Seed | 42 | Records one source of variability. It offers no quality benefit or guarantee of identical computation. |
| Validation and saving | Full validation every 25 updates; reports every 5; saves every 25 | Adds selection evidence and evaluation cost. Final validation is separate. |

The run completed 100 updates after a Metal failure required disabling global compilation. Validation selected update 74. The portable adapter reloaded for actual API and browser requests, including wrong quantities recorded in [results](results.md).

## Inference and the API share one service

An API lets another program request extraction or analysis. It uses the same service as the screen. Nutrition lookup reads local data. Training happens before serving.

| Choice | Default and benefit | Alternative and tradeoff |
| --- | --- | --- |
| Language | Python connects MLX, calculation, Gradio, and tests. | A JavaScript frontend supports custom interactions but adds a build and interface boundary. |
| Interface and API | Gradio supplies a screen plus `/extract` and `/analyze`. | FastAPI gives explicit API control with custom frontend work. Streamlit offers a Python interface but needs separate model API design. |
| Model lifetime | One process lazily loads and reuses a fixed base and optional adapter. A generation lock and UI queue allow one request at a time. | Per-request loading repeats work. More workers add concurrency and model allocations. Serialization makes requests wait under load. |
| Sampling | Greedy decoding chooses the highest-scored next token. MLX uses temperature zero; Transformers disables sampling. | Random sampling adds creative variation but can vary extraction. Greedy output can be wrong or differ across platforms. |
| Budget | 512 generated tokens; 1200 input characters | Bounds requests. Truncated output can fail validation. Larger limits add work. |
| Validation | After generation, check exact JSON keys, at most 20 items, finite positive numeric quantities or null, literal foods, and adjacent amounts/units. Retain rejected raw output. | Free text is harder to check. Schema-constrained generation can prevent structural errors but cannot prove correct foods or quantities. |
| Errors | Return `input_error` or `model_error` with available raw output. Report unknown foods and unsupported portions. | Guessing or substitute parsing hides failures and distorts evaluation. |
| Environment | Python 3.14, `uv`, lockfile, optional MLX and Transformers dependencies | System installs need fewer steps but can interfere with other projects. Optional dependencies keep lightweight checks separate from model packages. |
| Loading | Local model paths, no remote code execution, weights outside the repository | Automatic downloads ease setup but add network-dependent requests. Explicit downloads expose the artifact. |

Gradio operations use POST and an event stream. API quantities are decimal strings; raw model JSON uses numbers. See [API examples](../README.md#api).

Python 3.14 matches the checked local runtime without demonstrating a performance advantage. Older Python could broaden compatibility but needs dependency and runtime checks. The lockfile records local resolution. The Linux check installed extras without a frozen lockfile install; the cloud report records its package versions.

## Evaluation separates extraction from application behavior

Compare base and adapter in separate processes using identical frozen cases, prompt, base representation, greedy decoding, and token cap. Choose settings with validation data before viewing final results.

| Evidence | Question | Limit |
| --- | --- | --- |
| Field recall and food precision | Which foods, quantities, or units were missed, changed, or added? | Averages can hide wrong meals. Report counts and denominators. |
| Complete extraction | Does the full food/quantity/unit multiset match, including duplicates and extra items? | Correct extraction does not prove correct catalog matching. |
| Application correctness | Does the result, including errors and incomplete behavior, match expectations? | Rejection cannot erase a model error from extraction scores. |
| Parse and grounding failures | Did structure fail, or did valid JSON invent food absent from the input? | Passing does not prove full understanding. |
| Latency and memory | What did the recorded run use? | Weight size does not answer this. Separate loading from generation. MLX peak includes the model; process RSS is a lifetime peak. |
| Behavior tests | Do calculation, validation, service, and API meet their contracts? | Stub-model tests and coverage do not measure Qwen accuracy. |

Extraction scoring includes generation failures across 27 valid-input cases. Application scoring uses all 29 cases. The two invalid inputs earn credit only for rejection without generation. Quantity and unit credit need the correct literal food. Duplicates and extra predictions count. Schema-valid invented foods remain scored even if the app rejects them.

Pytest provides fixtures and parameterized checks; standard-library `unittest` avoids that dependency with different test setup. Ruff combines lint and formatting; separate tools add configuration. The repository sets an 80% source coverage gate. Fixed labels expose mistakes without relying on a subjective LLM judge. Real model, API, browser, and remote behavior require separate evidence.

GitHub Actions run `50746401497` passed the published implementation's 86 tests. The guard and launcher passed 128 local tests. Software test counts do not measure model accuracy or establish CI for later changes.

## Local serving and temporary cloud access

The CLI binds to `127.0.0.1` with sharing disabled. The browser retains one meal draft per session, asks one clarification at a time and supports short corrections or full-draft edits. Qwen extracts the initial meal and completed revised drafts; Python tracks confirmed fields and calculates calories. The existing `/extract` and `/analyze` APIs remain independent requests.

Follow-up questions preserve the meal while collecting missing amounts and preparation details. The controller accepts descriptions, follow-up answers and corrections through Message. A food-specific correction preserves the other confirmed foods. An explicit `replace meal with …` message replaces the whole draft; `start over` clears it. The Current meal summary has a visible heading and plain text rather than an input-style container.

The bounded test used Linux NVIDIA L4 in SageMaker CodeEditor `ml.g6.xlarge`. Transformers served the Mac export. All 11 files matched by size and SHA-256. Remote browser, Gradio-client, and raw HTTP requests reached the process. The [cloud report](../reports/cloud-verification.json) retains successes and failures.

A separate wrapper set `share=True` for a temporary public Gradio HTTPS tunnel without application login. Cloud hosting adds compute, storage, setup and lifecycle management. A local-machine tunnel depends on that machine remaining available.

The cloud process stopped at 07:35 UTC on December 21, 2026. Temporary control resources and staging were removed. Model, environment, and persistent storage were retained. Remote access requires a running session and verified URL. Local serving does not require that restart.

AWS is optional. Retained storage and active compute have separate costs; the completed test does not provide continuous hosting.

## Evidence and remaining uncertainty

The README, config, and source describe the implementation. Official metadata describe checkpoint files. [Results](results.md) record the experiment and actual requests without establishing a hardware speed winner. [Known issues](known-issues.md) track extraction failures, conservative validation, finite coverage, and the offline cloud endpoint.


## Preparation default for chicken breast

The independent `/analyze` API applies a labeled raw assumption when chicken-breast preparation is unstated. It checks the original input before selecting the raw meat-only record. Explicit cooked or other preparation details keep their own meaning. Missing quantities and unsupported units remain uncounted. This reduces clarification for a bare gram amount while making the assumed weight basis visible. It can differ from the food actually eaten, so the user can specify a cooking method instead.

The rule lives in calculation code, separate from the model's literal extraction and the catalog's exact aliases. API items retain the extracted food and include `assumption`; API responses include the disclosure for both complete estimates and partial subtotals. The conversation asks for preparation rather than applying this default. Evaluation reports identify the assumption policy separately from the catalog fingerprint. Historical model and application scores describe their recorded policy.


## Changes after testing

[Errors, changes and tradeoffs](iterations.md) documents the evidence behind the amount guard, preparation questions, one-input conversation, revised-meal routing and labeled summary. It records benefits and costs separately from the original frozen model results.


## December 21 food-group expansion

The catalog expanded from 45 to 124 saved records, with 79 additions across beef, pork, other proteins, produce, grains and starches, dairy, nuts and fats. The previous 45 records remain unchanged. [Food coverage](food-coverage.md) lists the groups and links exact source identities.

The implementation extends the pinned USDA catalog instead of adding a live lookup. This keeps source checks reproducible and calculations inspectable. The tradeoff is bounded coverage and specific names for cuts and preparations. New records accept grams or kilograms; unverified household portions remain unsupported. Conversation suggestions help users select a saved identity while preserving their amount. They do not silently resolve ambiguous foods.

Independent source and behavior reviews passed. The full suite passed 709 tests with 98.46% source coverage. These checks validate catalog data and application behavior. Selected live model checks are recorded separately; this expansion does not change the original frozen accuracy scores or the serving adapter.
