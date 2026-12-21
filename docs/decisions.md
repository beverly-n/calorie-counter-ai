# Why this calorie app uses this design

This project separates language understanding from calorie calculation. Qwen reads a meal and returns foods, quantities, and units. Python validates that output, matches a checked food record, and calculates estimated energy. This separation makes extraction, matching, conversion, and arithmetic errors easier to identify.

This document explains the implemented choices and their alternatives. It does not establish that training improves accuracy. The 2026-12-21 experiment completed 100 updates and frozen before/after evaluation. Remote access is not deployed. Read [actual results](results.md), including regressions and live quantity errors. The [README](../README.md) contains setup and command details.

## Beverly's choices and assistant defaults

An accepted choice records what Beverly selected. An assistant default records an implementation decision. The practical benefits below explain the design; they do not add personal reasons Beverly never supplied.

| Topic | Accepted choice | Recorded reason or boundary |
| --- | --- | --- |
| Application | Text-only calorie counter | Learn how the AI application connects and how to measure and improve accuracy. |
| Model's responsibility | Extract foods and amounts; code calculates calories | Understand each part and locate mistakes. |
| Starting model | `Qwen/Qwen3-4B-Instruct-2507` | Consider accuracy, speed, and memory together; use a popular, publicly available model. Popularity is not task accuracy. |
| Training location | Her Mac | A specific personal reason for this location is unrecorded. |
| Training method | LoRA | Understand training through small updates. |
| Missing grams | Try a verified serving conversion; otherwise leave the food uncounted and the meal incomplete | No additional personal reason is recorded. |
| Evaluation | Score food, quantity, and unit separately, plus the complete meal | Find specific mistakes and check whether the whole answer works. |
| Repository | New public personal repository | A personal reason for public visibility is unrecorded. |
| Access direction | Other people should be able to access the app; cloud hosting direction accepted | A paid resource, provider, allowance, publication, and deployment still need explicit authorization. |

USDA, the ten-food scope, TASTEset filtering, MLX, Gradio, Python settings, JSON storage, strict validation, and experiment settings are assistant implementation defaults. The source implements these defaults. Their implementation does not turn them into Beverly's personal rationale.

## The request passes through four checks

| Stage | What happens | Why it exists | Cost or limitation |
| --- | --- | --- | --- |
| Extract | Qwen returns JSON with literal food phrases, quantities, and units. | The model handles language rather than arithmetic. | The model can omit food, lose a modifier, or choose a wrong quantity. |
| Validate | Python checks the structure and rejects food text absent from the input. | Malformed output and some invented foods cannot reach calculation. | Valid JSON and literal text do not establish correct extraction. A shortened food phrase can still occur inside a longer input. |
| Match and convert | Exact aliases select a catalog record; grams or a checked food-specific portion establish weight. | Raw rice and cooked rice must not silently share a record. | Exact lookup rejects many reasonable phrases. Unsupported food remains uncounted. |
| Calculate | Python multiplies grams by energy per 100 g, then reports counted and uncounted items. | The calculation has an inspectable source and formula. | Generic source values and uncertain meal identity limit the estimate. |

A rules-only extractor would be predictable for fixed phrases and avoid model training. It would need more rules for language variation and would not meet Beverly's chosen training goal. Asking a model to predict calories directly would remove catalog work but make source values, portions, and arithmetic harder to audit. The service has no substitute parser when model extraction fails.

## Why Qwen3 4B is the starting model

A parameter is a learned model number. BF16 is the precision used in the official weight metadata below. More parameters usually mean more weight storage at the same precision. Weight storage does not measure request time, total memory, or meal accuracy.

The six candidates below come from saved official Hub metadata. The saved check is dated December 21, 2026. These are original checkpoint files, not the sizes of local Ollama models. GB means decimal gigabytes. No table entry is an accuracy or speed ranking.

| Candidate | Parameters | Approximate BF16 weight/index size | Original access and license | Practical benefit | Cost and appropriate role |
| --- | ---: | ---: | --- | --- | --- |
| [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) | 0.362 billion | 0.72 GB | Ungated, Apache-2.0 | Smallest weight footprint in this shortlist. | Meal behavior unknown. A lower-resource alternative if needed. |
| [Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) | 1.236 billion | 2.47 GB | Gated, Llama 3.2 Community License | Familiar training family from HW5. | Different task and distribution in HW5. Verify access and training compatibility. |
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | 1.544 billion | 3.09 GB | Ungated, Apache-2.0 | Smaller Qwen alternative; its card discusses structured output. | A different checkpoint from the class's 7B judge. JSON claims do not prove correct portions. |
| [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) | 3.213 billion | 6.43 GB | Gated, Llama 3.2 Community License | Familiar local Ollama serving family. | Installed Ollama weights are not automatically an MLX training artifact. Optional serving comparison. |
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | 4.022 billion | 8.05 GB | Ungated, Apache-2.0 | Selected instruction model with direct, non-thinking responses. Saved metadata showed substantial download activity. | Larger weight footprint than the smaller candidates. Task quality and training benefit require this experiment. |
| [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) | 7.616 billion | 15.23 GB | Ungated, Apache-2.0 | Familiar family and an optional larger-model comparison. | Largest weight footprint here. Its HW10 judge role does not prove food-extraction skill. |

The pinned Qwen3 revision is `cdbee75f17c01a7cc42f958dc650907174af0554`. A revision identifies the exact checkpoint version. Pinning prevents a later upstream change from silently changing the experiment. Its actual dtype and package versions belong in each run report.

These facts explain a feasible starting experiment. They do not demonstrate that Qwen3 is best. Earlier sentiment, proposal-answer, and retrieval homework used different tasks and scoring. Those scores cannot form a meal-extraction ranking. Compare one named alternative only if feasibility or validation results justify it. Do not tune model selection on the frozen final cases.

## Data supports two different jobs

Nutrition records provide energy values. Training examples teach extraction. TASTEset ingredient annotations do not supply calorie labels.

| Choice | Current default and benefit | Alternatives and practical tradeoff |
| --- | --- | --- |
| Nutrition | A ten-food USDA SR Legacy April 2018 snapshot retains FDC IDs, descriptions, energy values, and source portions. Fixed records make expected calculations inspectable. | Open Food Facts or manufacturer labels support specific products. Broader live lookup adds coverage, identity checks, network failures, and changing results. The USDA snapshot is historical and generic. |
| Food coverage | Dry oats, cooked white rice, roasted chicken breast, whole milk, plain whole-milk yogurt, apple, banana, hard-boiled egg, whole-wheat bread, and salted smooth peanut butter. | More foods improve coverage but require checked aliases, preparation, portions, and tests. Ten foods is a manageable default, not a grade or quality guarantee. |
| Storage | A bundled JSON catalog is readable and versioned. | SQLite helps indexed queries and persistent edits. A small read-only catalog does not need that setup. JSON changes require a new checked snapshot. |
| Extraction examples | Filtered TASTEset lines plus assistant-authored grams-first meals address ingredient text and the app's input style. | All-manual meals fit the app but take more labeling. Generated examples add variety but require independent checks. Source annotations and authored labels can still contain errors. |
| Source handling | Pin TASTEset commit `80bb783f521023db9193a90202fa9339afc8f678`, verify its hash, and keep its MIT notice. Reject broken spans and complex or ambiguous lines. | Repairing rejected rows retains more data but adds judgment and label risk. Strict filtering reduces variety. |
| Splits | Group source recipes before variants; keep authored meal/portion groups together; remove normalized input overlap and frozen-case overlap. | Random row splitting is less work but can place duplicates or variants in both learning and evaluation data. Grouping alone does not catch repeated ingredient text across recipes. |

The preparation report records 759 training and 105 validation examples. The frozen held-out file has 29 cases. Those cases are small and assistant-authored. They cannot establish broad nutrition accuracy. Hashes, source IDs, and the preparation audit support inspection; they do not prove every label correct.

RAG means retrieval-augmented generation. A model receives retrieved material before generating an answer. This app omits RAG because exact deterministic catalog lookup supplies the energy value directly to code. The lookup does not ask the model to generate calories from retrieved text. Adding RAG would add another model-dependent interpretation to evaluate without resolving the initial arithmetic task.

## Portions and arithmetic remain explicit

For a counted item, `kcal = grams × source_kcal_per_100g / 100`. Decimal arithmetic keeps base-ten values inspectable. The code sums unrounded energy first and rounds display values to one decimal with half-up rounding. Independently rounded item displays can differ slightly from the displayed sum. Decimal arithmetic does not make generic nutrition values exact.

Binary floating-point values fit ordinary JSON numbers but can introduce representation differences at rounding boundaries. Decimal requires explicit conversion and display rules. Fuzzy or embedding-based food matching could accept more phrases; it would also require checking that similar words do not select a different preparation or food. Exact aliases trade coverage for an inspectable matching rule.

Grams and kilograms are supported. Other units require a matching source portion for that food, such as a medium banana or a large hard-boiled egg. A generic serving, an unsized banana, plain rice, raw rice, and chicken broth do not inherit another record's value. Generic portions would be more convenient but would invent a weight.

Incomplete meals have `total_kcal: null` and a labeled `known_subtotal_kcal`. Every excluded item has a reason. An uncounted food is not a zero-calorie food. A `complete` response means all returned extracted items were counted. It does not prove the model found every food in the original meal.

## Training is a bounded experiment

LoRA means low-rank adaptation. It trains small added weight updates while retaining the base model. The saved adapter is those updates, not a standalone model. Beverly chose LoRA to understand training through small updates.

| Choice | Current default and benefit | Alternative and tradeoff |
| --- | --- | --- |
| Runtime | MLX LM trains and serves on Apple silicon. | PyTorch with PEFT supports a broad training ecosystem. A CUDA/Unsloth workflow is not a drop-in Mac workflow. |
| Base representation | Original unquantized checkpoint and ordinary LoRA. | Quantized LoRA reduces base-weight precision and may reduce memory, but changes the experimental condition and needs quality checks. Full fine-tuning updates all weights and adds training state. Prompting alone avoids training but does not demonstrate this learning goal. |
| Formatting | The same model chat template and system prompt are used for data and requests. Prompt masking trains the assistant output. | Inconsistent formats can make a comparison reflect formatting differences rather than useful learning. |
| Checkpoint selection | Save the adapter with the lowest validation loss, including a separate final validation pass. | Final-step selection is simpler but can retain a worse checkpoint. Training-loss selection can favor memorization. Test-score selection contaminates the final assessment. |
| Handoff | Fuse the adapter into full weights for a possible Linux Transformers backend. | Staying on the Mac avoids conversion. Direct MLX adapter use in PEFT or Ollama is not established. The exact merged weights passed a Transformers CPU load on the Mac. Linux execution remains unverified. |

Validation loss measures how well the model predicts the validation target tokens. Lower loss does not establish better meal extraction. The selected checkpoint can be the zero-update adapter if later updates do not improve validation loss.

All settings below are assistant defaults, not Beverly's supplied reasons or proven optimal settings. The checked config is [configs/lora.yaml](../configs/lora.yaml).

| Setting | Value | Benefit and tradeoff |
| --- | --- | --- |
| Update budget | At most 100 | Bounds the first experiment. It can undertrain or overfit; completion time is not guaranteed. |
| LoRA capacity | Rank 8, last 4 layers, scale 16, dropout 0 | Limits trainable updates. More rank or layers add capacity and training work; validation must determine usefulness. |
| Batch and accumulation | Batch 1, accumulation 1 | A cautious memory starting point. Larger effective batches change memory or update behavior. |
| Optimizer | Adam, learning rate 0.0001 | An explicit starting step size. A larger rate can damage behavior; a smaller rate can learn little within the budget. |
| Sequence cap | 768 tokens | Reject overlong examples before training instead of silently cutting labels. Longer caps increase work and memory. |
| Gradient checkpointing | Enabled | Recomputes intermediate values to reduce saved activation memory at a computation cost. |
| Seed | 42 | Records one source of variability. The number has no special quality benefit and does not guarantee identical computation. |
| Validation and saving | Full validation every 25 updates; reports every 5; saves every 25 | Records progress and selection evidence at additional evaluation cost. The final validation is separate. |

The recorded main run completed 100 updates with global compilation disabled after a Metal failure. Validation selected update 74. The exact portable adapter reloaded for real API and browser requests. See [results](results.md) for measured gains, rejected outputs and numeric failures. Lower validation loss did not prevent wrong quantities in live requests.

## Inference and the API share one service

An API is a programmatic way to request a result. For example, another Python program sends meal text to `/analyze` instead of typing into the screen. Nutrition lookup here is local data access, not a separate nutrition API call. LoRA training happens before serving; it is not repeated for each API request.

| Choice | Current default and benefit | Alternative and tradeoff |
| --- | --- | --- |
| Main language | Python connects MLX, the calculator, Gradio, and tests in one runtime. | A JavaScript frontend can support custom interactions but adds another build and interface boundary when paired with the Python model runtime. |
| Interface and API | Gradio supplies a screen and named `/extract` and `/analyze` operations using the same service. | FastAPI plus a custom interface gives explicit API control but adds frontend work. Streamlit offers a Python interface but requires separate model API design. |
| Model lifetime | One process lazily loads a fixed base and optional adapter, then reuses it. A lock serializes generation; the UI queue permits one request at a time. | Loading every request repeats load work. More workers increase concurrency and model allocations; current serialization adds waiting under load. |
| Sampling | Greedy decoding chooses the highest-scored next token. MLX uses temperature zero; Transformers disables sampling. | Random sampling adds variation useful for creative text but can vary extraction. Greedy output can still be wrong and is not guaranteed identical across platforms. |
| Output budget | Default 512 generated tokens; input cap 1200 characters | Bounds a request. A long answer can hit the output cap and fail validation; larger limits add work. |
| Output validation | Exact JSON keys, up to 20 items, finite positive numeric quantities or null, and literal food grounding. | Free text is harder to validate. Schema-constrained generation could prevent some structural errors but would not prove correct foods or quantities. Current validation occurs after generation. |
| Error behavior | Return `input_error` or `model_error` with available raw output. Keep unknown food and unsupported portions explicit. | Guessing or parsing a substitute answer can hide model failures and distort evaluation. |
| Environment | Python 3.14, `uv`, a recorded lockfile, optional MLX and Transformers dependencies. | System installs use fewer setup steps but can interfere with other projects. Optional dependencies keep lightweight checks independent of model packages. |
| Loading boundary | Local model paths and no remote code execution during load. Weights remain outside the repository. | Automatic downloads reduce setup steps but add network-dependent request behavior. An explicit download makes the artifact visible. |

Named Gradio operations use its POST/event-stream protocol. They are not ordinary HTTP GET routes. API responses use decimal strings for validated quantities; raw model JSON uses numbers. See the [API examples](../README.md#api).

Python 3.14 matches the checked local runtime. It is an implementation default, not a demonstrated performance advantage. Supporting an older Python version could broaden compatibility but needs a separate dependency and runtime check. The `uv` lockfile records dependency resolution; `pip` with pinned requirements is an alternative that needs its own reproducibility process.

## Evaluation separates extraction from application behavior

Use identical frozen cases, prompt, base representation, greedy decoding, and token cap for the base and selected adapter. Run them in separate processes. Choose settings on validation data before viewing final results.

| Evidence | What it answers | What it does not establish |
| --- | --- | --- |
| Food, quantity, and unit recall; food precision | Which fields were missed, changed, or added? | A good average can hide a wrong complete meal. Report counts and denominators. |
| Complete extraction correctness | Is the full food/quantity/unit multiset correct, including duplicate counts and extra items? | Correct extraction alone does not prove correct catalog matching. |
| Application correctness | Does the whole result, including error and incomplete behavior, match the expected result? | Rejection of invented food must not erase that model error from extraction scores. |
| Parse and grounding failures | Did JSON/schema validation fail, or did schema-valid output invent food absent from the input? | Passing either check does not prove the original input was fully understood. |
| Latency and memory | What resources did the actual run use under recorded conditions? | Model file size does not answer this question. Load time is separate from generation latency. MLX peak includes the model; process RSS is a lifetime peak. |
| Automated behavior tests | Do calculation, validation, service, and API behaviors meet their expected contracts? | Stub-model tests do not measure Qwen accuracy. Coverage is a code measure, not task success. |

Extraction scoring uses 27 valid-input cases, including generation failures. Application scoring uses all 29 cases. The two invalid-input cases earn credit only if rejected without generation. Quantity and unit credit require the correct literal food; duplicates and extra predictions matter. Schema-valid invented food remains a scored prediction even when the app rejects it.

The project uses pytest, Ruff, and an 80% source coverage gate for lightweight checks. That coverage value is a repository setting, not an invented final-project rubric threshold. Real model, API, browser, and remote requests need their own evidence. An LLM judge alone would add subjective errors; fixed expected labels make mistakes inspectable.

Pytest provides fixtures and parameterized behavior checks. Standard-library `unittest` avoids that dependency but uses different test scaffolding. Ruff supplies lint and formatting in one tool; separate linters and formatters add configuration. GitHub Actions is prepared to repeat lightweight checks on Linux. It does not train the model or establish model accuracy, and no remote CI run is claimed before publication.

## Local serving and remote deployment are separate

The server binds to `127.0.0.1` with sharing disabled. It is local-only. A localhost API request does not establish access from another computer. Remote access is not deployed, so the syllabus's remote-access requirement remains unresolved.

Independent hosting can keep the app available without Beverly's Mac. It needs a compatible runtime, verified full-weight export/load, resource sizing, access configuration, funding, and an actual remote client check. Linux does not directly run this Apple-silicon MLX environment. The optional Transformers backend accepts merged full weights; its existence does not prove the handoff works.

Temporary Mac-backed Gradio sharing is an alternative. It depends on the Mac and local process remaining available. Sharing is disabled. Enabling it requires a deployment decision. AWS is an option rather than a rubric mandate. Account access and organization billing do not establish a final-project spending allowance.

Funding remains unconfirmed for the proposed paid final-project host. That uncertainty blocks starting the planned cloud environment. Running the local app does not resolve the funding or remote-access requirement.

## Evidence and remaining uncertainty

The local README, config, and source establish the implemented design. Saved official metadata establish the model table's checkpoint facts. Earlier planning statements such as "not run" are historical, not current experiment results. This document intentionally leaves measured results to the run reports.

The bundled [official metadata summary](model-sources.json) retains source URLs, exact revisions, parameter counts, weight bytes, and access/license fields for the six candidates. Metadata describe checkpoint files; they do not establish task accuracy or measured runtime performance.

The [results](results.md) record the completed local experiment and software checks. Raw reports retain resource observations; failed live calls do not establish useful performance. [Open issues](known-issues.md) track model-quality failures and remote access. Linux execution, hosting funding and remote deployment remain unresolved.
