# Measured results

The selected LoRA improved extraction on a small frozen set but introduced errors. Live requests also exposed wrong quantities. An amount guard later rejected those outputs and withheld totals. The selected model ran on a Linux L4 through a temporary remote endpoint. These results do not establish general calorie accuracy.

## Training and evaluation

The base model is `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`, unquantized BF16. Training completed 100 updates with a batch size of one on the Mac, using MLX 0.33.0 and MLX LM 0.32.2. That is less than one pass through the 759-example training split. The 105-example validation split selected update 74, loss 0.01526434. The final 100-update weights remain separate. See [training report](../reports/training.json) and [metrics](../reports/training-metrics.jsonl).

The compiled run failed after four updates with a Metal Internal Error. A fresh run completed with `MLX_DISABLE_COMPILE=1`, preserving the model, precision, data and numeric config. The failed GPU operation was not identified. A successful workaround does not prove a compiler defect.

Base and LoRA evaluation used separate processes with the original ten-food catalog, the same frozen 29 cases and prompt, greedy decoding, a 512-token output cap and BF16 representation. Checkpoint selection did not use the trained final-test results. The frozen SHA-256 is `6bb2b962019e5a9995d25d969ed1f964725ea54b49502b5ffaf61181fb497b02`.

| Measure | Base | Selected LoRA |
| --- | ---: | ---: |
| Food recall | 16/31, 51.6% | 27/31, 87.1% |
| Quantity recall, with correct food | 14/31, 45.2% | 26/31, 83.9% |
| Unit recall, with correct food | 13/31, 41.9% | 25/31, 80.6% |
| Food precision | 16/30, 53.3% | 27/32, 84.4% |
| Complete extraction | 12/27, 44.4% | 19/27, 70.4% |
| Strict application correctness | 14/29, 48.3% | 21/29, 72.4% |
| False-positive food mentions | 14 | 5 |
| Missed food mentions | 15 | 4 |
| Invalid JSON/schema cases | 0 | 1 |
| Schema-valid food-grounding failures | 0 | 3 |

[Base outputs](../reports/base-evaluation.json) and [adapter outputs](../reports/adapter-evaluation.json) retain every input, expected result, prediction, raw output and failure. Extraction uses 27 valid-input cases, including failures. Application scoring also includes two invalid-input guards.

The scores require an exact match to the expected foods, quantities, units and application behavior. Converting 0.207 kg to 207 g gives equivalent weight but fails that rule. These scores do not measure calorie accuracy for arbitrary meals. The cases are small and assistant-authored; training used one seed.

Training helped oats/milk, slices, fractions and duplicate-food cases. It also produced misspelled banana text, invalid null food and incorrect non-meal behavior. The parser rejected four outputs. The reports retain the improvements and regressions.

A separate full pass through the existing 759 training examples is documented in [Longer training and GPU recovery](training-followup.md). Validation selected update 699. Paired strict application scores improved from 21/29 to 23/29 on the original cases and from 33/40 to 37/40 on additional probes, with two original-case regressions. The original serving adapter and historical results below remain unchanged.

## Saved catalog expansion

At this stage, the catalog contained 40 records, including FDC 171077 for raw, skinless, boneless chicken breast meat only. Its source value is 120 kcal per 100 g, so 500 g calculates 600.0 kcal in deterministic tests. Bare chicken breast remains ambiguous. The 30 additions preserve the original ten record dictionaries and all 30 included source portions. A rerunnable standard-library checker verified every food ID, exact description, nutrient 1008 KCAL energy ID and value, and included source portion against the pinned USDA archive. See the [source report](../reports/catalog-source-check.json) and [rerun command](../README.md#verify-the-catalog-source).

Separate deterministic tests cover new-food calculations, raw and cooked identity, ambiguous bare beef and pasta, missing amounts, unsupported cups, and partial subtotals. For example, 500 g raw 90% lean ground beef calculates 880.0 kcal, while 500 g raw 80% lean ground beef calculates 1270.0 kcal. These software checks use source values; they do not call the model. All new entries require grams or kilograms. Exact cooked-pasta and spaghetti aliases use the selected enriched, no-added-salt record as a generic average. Unlisted whole-wheat, protein, sauce, raw, and dry modifiers do not inherit that record.

The 39-record version passed 168 local software tests with 98.10% source coverage, Ruff lint and formatting. The 40-record data version passed 38 focused catalog tests and the full source check. A subsequent local suite passed 184 tests with 98.13% coverage. Twelve deliberate source-field mutations were rejected against the pinned archive. These saved results describe their recorded source versions; later UI formatting edits need separate checks.

The screen reports **No foods could be counted** when no returned item was counted. It still shows a known subtotal when some items were counted, including tiny amounts that round to zero. Detailed item reasons remain available.

The frozen cases, expectations and raw reports remain unchanged. Their scores describe the original ten-food condition. Eight selected live requests matched expected outcomes for the expanded catalog. They included ambiguous beef and chicken, specific raw and roasted meats, cooked spaghetti, a spaghetti-and-beef meal, and the rice-and-chicken regression. This is a local integration check, not a new frozen evaluation or proof that all 40 foods extract correctly. The saved API examples below retain their original outcomes.

## Original local API and browser checks

The portable adapter in `artifacts/lora` loaded into the localhost server. `/extract` returned correct foods and amounts for `100 g cooked white rice and 150 g roasted chicken breast`. Client `/analyze` and raw POST/event-stream calls returned the checked 377.5 kcal.

The initial 13-call live check matched 3 expected outcomes. Six cold/warm `/analyze` calls repeated the same banana input. Separate `/extract` and raw POST banana calls also failed. The 3/13 result is not an independent accuracy estimate. Banana calls returned `model_error` after the model wrote `baanana`. The missing-amount case extracted a wrong food phrase. There were no client transport exceptions. All five warm banana calls failed correctness, so their timings do not establish speed for successful requests. Separate successful protocol checks do not replace these failures.

Inspect the [retained live failures](../reports/live-api-checks.json) and [successful protocol calls](../reports/live-api-success.json).

Before the amount guard, native Chrome checks verified the textbox, button, source details and results. A checked rice/chicken meal returned 344.6 kcal. Unsupported rice and chicken broth remained uncounted. `50 g dry oats and 200 g whole milk` exposed a numeric error. Milk became 20 g, giving 201.7 kcal instead of the checked 311.5 kcal. The calculator correctly used the wrong extracted amount. See [open quality issues](known-issues.md).

## Amount validation after training

Local API checks outside the frozen experiment exposed invented amounts. The original service returned 295.0 kcal for `some cooked white rice and a piece of roasted chicken breast`, after the model invented 100 g of each. It also accepted the milk error described above.

An independently reviewed software guard checks each proposed amount and unit beside its literal food occurrence. It does not retrain the model, fill missing amounts or repair raw JSON. Unsupported claims request grams and produce no total. The conservative grammar can reject valid complex phrasing.

| Actual local input | Before the guard | With the guard |
| --- | --- | --- |
| `150 g cooked white rice and 100 g roasted chicken breast` | Complete, 360.0 kcal | Complete, 360.0 kcal |
| `some cooked white rice and a piece of roasted chicken breast` | Invented 100 g each; complete, 295.0 kcal | `model_error`, asks for an explicit amount; no total |
| `50 g dry oats and 200 g whole milk` | Milk became 20 g; complete, 201.7 kcal | `model_error`; no total |
| `a bowl of rice and some chicken` | Incomplete; no total | Incomplete; no total |

The [actual rechecks](../reports/guard-live-api-checks.json) retain the wrong raw model outputs and the guarded application response. The guard prevents these observed incorrect totals. It does not establish better raw extraction accuracy or detect every omitted food.

`1 cup cooked white rice` used the checked 158 g source measure and returned 205.4 kcal without an amount in grams. `1 medium banana` produced `ba` and was rejected. `1 large hard-boiled egg` produced an incorrect unit and was rejected. See [source-portion calls](../reports/guard-source-portions.json). Supported catalog entries do not guarantee successful model extraction.

Replaying the saved base and adapter raw outputs through the amount guard preserved the original strict scores, 14/29 and 21/29. The adapter's egg case changed from incomplete to rejected and remained incorrect. This [replay](../reports/guard-replay-summary.json) made no model calls and is not an independent evaluation. The original reports remain unchanged.

## Actual Linux and remote-access check

The selected merged weights ran on AWS SageMaker CodeEditor `ml.g6.xlarge` with an NVIDIA L4, 24 GiB GPU memory, and 16 GiB host memory. All 11 transferred files matched the selected Mac export by size and SHA-256. Transfer required no retraining or change to the exported weight values. The cloud test used the original ten-food catalog with the amount guard. The 40-record expansion was tested locally.

The runtime recorded Python 3.14.6, Torch 2.16.0+cu132, Transformers 5.27.1, CUDA 13.2, and Gradio 6.34.0. Dependencies were installed from the project extras rather than a frozen lockfile. See the [cloud verification report](../reports/cloud-verification.json).

| Actual remote request | Observed result |
| --- | --- |
| `/extract`, `100 g cooked white rice and 150 g roasted chicken breast` | Correct food, amount, and unit fields. |
| `/analyze`, `150 g cooked white rice and 100 g roasted chicken breast` | Complete, 360.0 kcal. |
| `/analyze`, vague known foods | Raw output invented 100 g each. The guard returned `model_error` and no total. |
| `/analyze`, `50 g dry oats and 200 g whole milk` | Raw milk amount was 20 g. The guard returned `model_error` and no total. |
| `/analyze`, `1 cup cooked white rice` | Complete, 158 g using source portion `83928`, 205.4 kcal. |
| `/analyze`, `100 g rice and 100 g chicken broth` | Invalid JSON and `model_error`. This was an extraction failure. |
| Raw HTTP POST and event stream | Both returned HTTP 200. The completed event contained the checked 377.5 kcal rice/chicken result. |
| Native Chrome typing and button clicks | The clear meal showed 360.0 kcal. The vague meal requested an amount and showed no total. |

These requests verified remote access and the listed examples. They are not a frozen evaluation or a 6/6 model-accuracy result. The original extraction and strict application scores remain unchanged. The cloud run retained the raw quantity errors.

The first request recorded 45.54 seconds of model loading. Later observed generation took about 1 to 2 seconds. Load time, generation time, and client wall time are separate fields. These requests were not a controlled Mac-versus-cloud speed comparison.

The default CLI kept `share=False`. A separate cloud wrapper used `share=True` to provide the tested temporary public HTTPS URL without an application login. The process stopped after remote-access verification. That URL is offline. Temporary control resources and staging were cleaned up. The model, environment, and 50 GB persistent storage were retained.

The cloud report records shutdown verification and its limits. An early manual stop ended the test before the scheduled deadline, so future schedule delivery was not observed. A future presentation needs another bounded start and a new verified URL.

## Software and artifact checks

The suite passed 709 software tests with 98.46% source coverage. Ruff lint and formatting passed. GitHub Actions run `50776193252` passed for commit `e2ab6d1`. These checks validate software behavior; they do not measure general model accuracy. Historical [amount-guard checks](../reports/guard-software-checks.json) record the earlier 128-test stage.

[Original check output](../reports/software-checks.txt) and [original source hashes](../reports/checked-source-hashes.json) identify the implementation used for the completed training experiment. The amount guard is a later software change; it does not alter that recorded experiment.

The selected adapter contains 7,346,008 bytes and matches its recorded SHA-256. Actual fused weights loaded with Transformers on the Mac's CPU, with no missing, unexpected or mismatched keys and finite logits. A trained matrix differed from the base. That report establishes the Mac export/load path. The cloud report establishes Linux loading and requests for the same full-file export.

The [export/load report](../reports/main-export-transformers-check.json) records the exact selected adapter and checks.

The local CLI binds only to localhost. The temporary cloud test ended without an active presentation endpoint. Presentation delivery remains separate from the completed test. This experiment establishes no model or runtime speed advantage.

## Evaluation across catalog versions

The frozen 29-case inputs and extraction labels are unchanged. Their original application-status labels describe the ten-food catalog in [the version 1 snapshot](../data/evaluation-catalog-v1.json). The original base and adapter reports retain those historical results.

Application expectations use the catalog supplied to each evaluation. For example, the frozen fried-and-roasted chicken case becomes complete when fried chicken is supported. Each case retains `frozen_expected_status` alongside the expected result for the evaluated catalog. Report metadata includes `catalog_sha256` for its food records, aliases, source and portion mappings, plus the food count. Application scores from different catalog hashes combine catalog and model effects. They cannot establish a model improvement alone.

## Chicken preparation verification

At this stage, the catalog contained 45 records. Five additions cover grilled, stewed, braised, fried and rotisserie chicken breast meat only. The original 40 records are unchanged. All 45 source records and 30 included portions match the pinned USDA archive.

Actual local model/API requests returned 151.0 kcal for 100 g grilled chicken, 187.0 for fried, 151.0 for stewed and 137.0 for rotisserie. The mixed rice/grilled-chicken meal returned 346.0 kcal. Raw and roasted regression requests returned 120.0 and 165.0 kcal per 100 g. Bare cooked and unsupported boiled descriptions stayed incomplete. Braised chicken produced the invented name `bailed chicken breast` and was rejected. The oats/milk request also retained a quantity error. All outcomes are saved in [the request report](../reports/chicken-verification.json). These selected checks do not establish general model accuracy.

Native Chrome verified the 45-food disclosure, the cooking-method choices for explicit cooked chicken and the grilled-chicken result. The completed local suite passed 203 software tests with 98.45% coverage. Ruff lint, formatting and diff checks passed. Source data and application behavior were reviewed independently. This check preceded the raw-weight default and did not retrain the model or restart the cloud process.

## Labeled raw-weight default

The `/analyze` API uses a disclosed raw-weight assumption for chicken breast when preparation is unstated. The API retains the original food phrase and exposes an assumption field. The screen displays the assumption for complete and partial results. Explicit cooked and other preparation details cannot trigger this fallback.

Actual model/API checks returned 600.0 kcal with the disclosure for `500 g chicken breast`, 315.0 kcal with the disclosure for rice and unqualified chicken breast, and 151.0 kcal without an assumption for explicit grilled chicken. Explicit cooked chicken remained incomplete with no raw assumption. A no-amount chicken request still caused the model to invent a quantity. Validation rejected it and withheld the total. Four of five predeclared response expectations matched, with all outcomes retained in [the default report](../reports/raw-assumption-checks.json).

The final local suite passed 251 tests with 98.39% coverage. Independent review, Ruff lint, formatting and diff checks passed. Native Chrome verified the introduction and the visible 600.0 kcal raw-weight disclosure. Complex descriptions can still require clarification, and extraction errors remain. No model, prompt, source catalog, training or frozen experiment result changed for this feature.

## Conversation checks

The browser moved from independent full-meal submissions to a session-local conversation with one Message input. This changed interaction and validation; it did not retrain the model or update the original frozen scores. [Errors, changes and tradeoffs](iterations.md) explains the layout and state-management decisions.

| Selected real-model check | Observed result |
| --- | --- |
| `500 g chicken breast`, then `roasted` | Preparation question, then 825.0 kcal with the amount retained. |
| Replace that food with `500 g raw chicken breast` | Updated draft and 600.0 kcal. |
| Full revised meal, 150 g cooked white rice and 200 g grilled chicken breast | Model quantity error; no total. The latest draft remained visible, including on retry. |
| Corrected full meal, 150 g rice and 100 g roasted chicken breast | Same Message input accepted the revision and returned 360.0 kcal. |
| Explicit whole-meal replacement with 100 g cooked white rice | Old foods removed; 130.0 kcal. |
| Reset and a separate browser-client session | Remembered meal cleared; the separate rice session had no chicken from the first session. |

The [recorded requests](../reports/conversation-checks.json) preserve drafts, raw model outputs, errors and totals. These selected integration checks do not establish general conversation or calorie accuracy. Unsupported wording and model omissions remain. The Current meal summary exposes retained fields; the input text alone is not a reliable record of the entire remembered meal.

The [preparation-order check](../reports/word-order-checks.json) returned 151.0 kcal for both `100 g grilled chicken breast` and `100 g chicken breast grilled`, resolving to the same USDA record while retaining literal model output. Seven runtime aliases handle these bounded chicken preparation reversals. Source food records are unchanged; unsupported modifiers remain unresolved. Two successful examples do not establish order independence for arbitrary foods or descriptions.

## Food-group expansion

The requested scope grew from 45 to 124 saved records, with 79 additions across beef, pork, other proteins, produce, grains and starches, dairy, nuts and fats. The previous 45 records remain unchanged. [Food coverage](food-coverage.md) lists the groups and links exact source identities.

The implementation extends the pinned USDA catalog instead of adding a live lookup. This keeps source checks reproducible and calculations inspectable. The tradeoff is bounded coverage and specific names for cuts and preparations. New records accept grams or kilograms; unverified household portions remain unsupported. Conversation suggestions help users select a saved identity while preserving their amount. They do not silently resolve ambiguous foods.

Independent source and behavior reviews passed. The full suite passed 709 tests with 98.46% source coverage. These checks validate catalog data and application behavior. Selected live model checks are recorded separately; this expansion does not change the original frozen accuracy scores or the serving adapter.

The eight selected live requests covered one addition per group. Seven matched the expected USDA record and 100 g total. `100 g raw turkey breast meat only` produced `raw turkey breast meat`, dropping `only`; exact matching left it uncounted. This is a retained extraction failure, not missing source data. See [raw requests](../reports/food-groups-live-checks.json). A native browser check also returned 143.0 kcal for 100 g roasted lean pork tenderloin.

## December 21 serving extraction retry

A valid chicken-and-rice request exposed malformed model JSON. A formatting instruction and an unconstrained retry did not resolve all selected failures. Serving now permits one constrained second generation after extraction validation fails. Both attempts remain inspectable; strict amount and food checks still apply. This adds latency and a dependency, and does not establish unrestricted meal accuracy. The original single-generation evaluation and adapter remain unchanged. See [input reliability](input-reliability.md) and its linked raw report.


Final selected checks: 29/29 supported meals matched the expected USDA identities, grams and totals; 10/10 vague or unsupported requests received no total; 9/9 correction and compact-portion checks passed. The integrated software suite passed 749 tests with 98.58% source coverage. Ruff lint, formatting and diff checks passed. These are selected acceptance checks, not a population accuracy estimate.
