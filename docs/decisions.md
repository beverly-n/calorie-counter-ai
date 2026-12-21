# Why the app uses this design

Calorie Counter AI turns a written meal description into a calorie estimate. Qwen, a language model, identifies the foods and amounts. Python checks those details, finds matching food records from the United States Department of Agriculture, or USDA and calculates the estimate. This division makes it easier to tell whether a mistake came from reading the meal, choosing a food record or doing the calculation.

For example, `150 g cooked white rice and 100 g roasted chicken breast` returned 360.0 kcal, or dietary Calories, in recorded local and cloud checks. That result shows that this particular request worked. It does not establish accuracy for other meals. [Measured results](results.md) include successful requests, failures and evaluation scores.

## Why the model reads the meal and Python calculates calories

The model handles variations in written descriptions. It returns food names, amounts and units in JSON, a structured text format that programs can read. It does not supply the calorie values.

Python checks the response before using it. Food names must appear in the input, and claimed amounts must be written beside the relevant food. Python then looks for an accepted name in the saved food catalog. Raw and cooked foods have separate records because their energy per gram can differ.

For each matched food, Python multiplies its weight in grams by the USDA calories per 100 g, then divides by 100. For example, 150 g of cooked white rice at 130 kcal per 100 g contributes 195 kcal. Python adds the unrounded item values and rounds the total to one decimal place. Decimal arithmetic makes the rounding rules explicit; it cannot make an average nutrition value exact for a particular plate of food.

A model that predicts calories directly would combine language interpretation, food selection and arithmetic in one answer. That would make errors harder to inspect. A parser built entirely from rules would avoid model training, but it would need rules for each supported wording pattern. Neither alternative was evaluated as a replacement.

These checks have limits. They can reject valid but complicated descriptions, and they do not detect every food the model omits. The validator also rejects some correct responses when repeated identical foods with different amounts appear in a different row order. [Known issue Q7](known-issues.md) records that defect.

## Why Qwen3 4B was used

The project uses `Qwen/Qwen3-4B-Instruct-2507`, an instruction-following model with about four billion parameters. Parameters are learned numbers that determine how a model responds. This version produces direct answers without a separate reasoning response.

The following candidates were compared using saved model information. Only the selected Qwen3 model was evaluated on this meal task. File size, download activity and performance on other tasks do not establish meal-extraction quality.

| Candidate | Approximate model size | Approximate BF16 file size | Practical consideration |
| --- | ---: | ---: | --- |
| SmolLM2-360M-Instruct | 0.362 billion parameters | 0.72 GB | It has the smallest files in this comparison. Its meal accuracy was not measured. |
| Llama-3.2-1B-Instruct | 1.236 billion parameters | 2.47 GB | It is a smaller alternative, but access and training compatibility need checks. |
| Qwen2.5-1.5B-Instruct | 1.544 billion parameters | 3.09 GB | It is a smaller Qwen alternative. Its structured-output claims do not prove correct food amounts. |
| Llama-3.2-3B-Instruct | 3.213 billion parameters | 6.43 GB | It offers another model size. A model packaged for Ollama cannot be assumed to work directly with the Mac training tools. |
| Qwen3-4B-Instruct-2507 | 4.022 billion parameters | 8.05 GB | It is the selected model. Its larger files require more storage than the smaller candidates. |
| Qwen2.5-7B-Instruct | 7.616 billion parameters | 15.23 GB | It has the largest files in this comparison. Its meal accuracy was not measured. |

BF16 is the numeric format used to store the model weights in this comparison. These sizes describe the saved files, not the total memory needed to run or train a model. The Llama models require access approval and use the Llama 3.2 Community License. The other candidates can be downloaded without access approval and use Apache-2.0. [Saved model information](model-sources.json) contains the source links, licenses and exact versions.

The selected Qwen3 revision is fixed in the project configuration so an upstream model update cannot silently change the experiment. This model was a starting point for testing; the candidate table does not establish that it is the best model for the task.

## Why nutrition data is stored with the app

The app includes 124 records from the USDA SR Legacy April 2018 dataset. Each record retains its source identifier, food description, energy value and any checked household portions. A source checker compares the saved records with the original archive. [Food coverage](food-coverage.md) describes the supported foods and links the check results.

Keeping the catalog in the repository makes the inputs to each calculation inspectable. Requests do not need a nutrition service, credentials or a network connection. The cost is limited coverage. Adding another food requires checking its identity, preparation and source values.

A live service such as Open Food Facts could provide more product-specific information. It would also require handling unavailable services, changing records and uncertain matches. SQLite, a small database, could support searches and edits, but the read-only catalog fits in a JSON file without database setup.

The app does not use retrieval-augmented generation, or RAG. RAG supplies retrieved information to a model before it answers. Here, Python reads the matched nutrition record directly and performs the calculation. Asking the model to interpret retrieved calorie values would add another step to evaluate.

## Why food identity and portions must be explicit

An amount alone does not identify a food. Ground beef needs a fat percentage and preparation. Plain pasta needs a dry or cooked description. Skin, breading and sauce cannot be assumed to belong to a meat-only record.

Accepted names map to specific saved records. For example, `raw chicken breast` selects the skinless, boneless, meat-only record. The exact phrases `cooked pasta`, `cooked spaghetti`, `boiled pasta` and `boiled spaghetti` select a generic enriched, no-added-salt cooked-pasta record. That is an approximation, not a claim about a recipe or brand. Whole-wheat, protein-fortified, sauced, raw and dry descriptions cannot silently use that record.

All listed foods accept grams or kilograms. Only the original ten foods have checked household measures, such as a cup of cooked white rice. The added foods require mass measurements. A generic serving or an unsized banana cannot inherit a guessed weight. In recorded requests, the rice cup worked, while medium-banana and large-egg requests failed model extraction despite having catalog support.

The browser conversation asks how plain chicken breast was prepared. The independent `/analyze` API has a different policy: it can assume raw weight for unqualified chicken breast with an explicit gram or kilogram amount. It checks the original input and displays the assumption. Explicit cooking details prevent that default. The response retains the model's food phrase and includes an `assumption` field. This convenience can differ from the food actually eaten, so callers should specify preparation when they know it.

If any extracted item cannot be counted, `total_kcal` is `null`. The response gives a `known_subtotal_kcal` for counted items and explains exclusions. If nothing can be counted, the screen says so. An excluded food does not have zero calories. A complete result means all returned items were counted; it does not prove that the model found every input food.

## Why training and evaluation use separate data

Nutrition records supply calorie values. Training examples teach the model to identify foods and amounts. TASTEset supplies ingredient annotations without calorie labels. Filtered TASTEset lines and assistant-authored examples produced 759 training examples and 105 validation examples.

Preparation keeps related recipe examples together, checks for repeated input text across groups and removes overlap with the final evaluation cases. The source version and file checksums are saved so the preparation can be inspected. Rejecting ambiguous or broken examples reduces labeling risk but also removes language variety. Authored examples fit the app's input style, but they can contain mistakes and do not represent every way people describe meals.

Training data teaches the model. Validation data helps choose a saved training state, called a checkpoint. Frozen evaluation cases are kept separate to measure the chosen model afterward. Selecting a checkpoint using final evaluation scores would make those scores less independent.

## Why training uses LoRA on the Mac

LoRA, or low-rank adaptation, trains a small set of added weight changes while retaining the original model. Those changes form an adapter. The adapter needs the matching base model and cannot run alone.

MLX LM provides training and inference on Apple Silicon. Training uses the original, unquantized model. Quantization stores weights with fewer bits and can reduce memory, but it changes the experiment and needs its own quality checks. Training all model weights would require more training state. Using prompts alone would avoid training, but would not measure the benefit of adaptation.

The original run used a 100-update budget and batch size one, so it saw less than one full pass through the training set. The settings limit the experiment's size; they are not proven optimal. [The training configuration](../configs/lora.yaml) records rank 8, the last four layers, scale 16, dropout 0, Adam with learning rate 0.0001, a sequence limit of 768 tokens and seed 42. Tokens are the pieces of text the model processes. A seed controls some training randomness; it does not guarantee identical results. Gradient checkpointing reduces stored intermediate values by recalculating them when needed. Longer sequences, larger batches or more trainable weights require separate memory and quality checks.

Training and requests use the same chat format and instructions. Training computes its target loss on the assistant response rather than the prompt. Validation checks how well the model predicts the expected response text. The wrapper saves the adapter with the lowest validation loss, including a separate final validation check. It can retain a zero-update adapter if training never improves that loss. Lower loss alone does not establish better meal extraction.

The first compiled run stopped with a Metal Internal Error, a failure reported by the Mac GPU runtime. A fresh run completed after global compilation was disabled. The exact failed GPU operation remains unidentified. The completed 100-update run selected update 74. A separate 759-update experiment selected update 699. That candidate improved aggregate scores but also introduced regressions. It remains separate from the serving adapter. [Training follow-up](training-followup.md) records the comparison and recovery attempts.

## Why the browser and API share one service

Gradio provides the browser interface and an application programming interface, or API, that other programs can call. Both use the same extraction and calculation service. `/extract` returns validated food details and available raw model output. `/analyze` adds food records, weights, calorie estimates and reasons for exclusions.

Python connects the model, catalog, calculations and interface. A custom JavaScript interface or FastAPI service would offer more control but require additional interface code. The project uses Python 3.14, `uv` and a dependency lockfile to record the local environment. Optional model packages keep ordinary software tests separate from model installation. The cloud test recorded its package versions but did not install from a frozen lockfile.

The server loads local model files on the first request and reuses them. A lock allows one generation at a time. This avoids repeated loading and overlapping model allocations, but callers must wait when the model is busy. Missing model files are not downloaded during a request, and loading does not execute remote model code.

Both backends use greedy decoding: at each step, the model chooses the highest-scored next piece of text. MLX uses temperature zero; Transformers disables random sampling. This reduces variation between requests, but the model can still be wrong and results can differ across platforms. Requests are limited to 1200 input characters and 512 generated tokens. These limits bound work, but a cut-off response can fail validation.

Validation checks the JSON structure, at most 20 items, valid positive quantities or missing values, literal food names and adjacent amounts. Failures return `input_error` or `model_error` and retain available raw output. The app does not substitute guessed results. API clients submit a request and read its result through Gradio's event stream. [API examples](../README.md#api) show the client and HTTP procedures.

## Why the conversation retains a meal draft

Each browser session keeps its own meal draft. The user enters meals, answers and corrections in Message. Python retains confirmed amounts and preparation details, asks one question at a time and applies supported corrections. Qwen reads initial descriptions and completed revised drafts.

A food-specific correction preserves other confirmed foods. `replace meal with` followed by a description replaces the whole draft. The read-only Current meal summary shows what the app retained. This makes state visible, but the controller supports a limited correction grammar rather than unrestricted conversation. The independent API operations do not retain this browser conversation state.

## How the evaluation separates model and application errors

Base and adapted models use the same cases, instructions, numeric precision, greedy decoding and output limit in separate processes. Extraction scoring checks whether food names, quantities and units match the expected items. It counts duplicates, omissions and extra foods. Application scoring also checks the expected result or error. Rejecting an invented food does not turn that extraction into a correct prediction.

The original set contains 27 valid meal inputs and two invalid inputs. The invalid inputs count as correct application behavior only when rejected without model generation. Exact scoring can reject a physically equivalent answer, such as 207 g in place of an expected 0.207 kg. This makes the scoring rule clear but limits what the score means.

Historical comparisons retain ten-food and 45-food catalog snapshots. The app's 124-record catalog is separate. Comparing application scores across different catalogs mixes food-coverage changes with model changes. The small, assistant-authored sets and one training seed do not establish accuracy on arbitrary meals.

Software tests check calculation, validation and conversation behavior. They do not measure Qwen's accuracy. Timing reports separate model loading from generation, and memory reports depend on what the runtime measures. Neither model file size nor a few observed requests establishes a hardware speed advantage. [Measured results](results.md) retains the definitions, outputs and limits.

## Why remote access was a temporary test

The default command serves only on the local machine with sharing disabled. For Linux testing, the selected adapter was combined with its base weights into one model directory. All 11 transferred files matched the Mac export by size and checksum. Transformers loaded that export on an NVIDIA L4 in AWS SageMaker CodeEditor, using `ml.g6.xlarge`. Browser, API-client and raw HTTP requests reached the model.

A separate wrapper enabled a temporary public Gradio HTTPS link without an application login. The cloud process stopped after verification, and that endpoint is offline. Temporary control resources and staging were removed; the model, environment and persistent storage were retained. Retained storage and running compute have separate costs. A local-machine tunnel depends on the local machine staying available.

This test established that the recorded model export could run remotely. It did not establish continuous hosting, authenticated access or direct compatibility between an MLX adapter and PEFT or Ollama. Remote use needs a running process and a verified URL. [The cloud report](../reports/cloud-verification.json) records the tested environment, requests and shutdown evidence.


Serving allows one constrained second generation after extraction validation fails. This adds latency and a dependency while retaining strict validation and both raw attempts. Evaluation remains single-attempt by default. See [input reliability](input-reliability.md).
