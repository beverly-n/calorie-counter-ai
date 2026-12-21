# Calorie Counter AI technical overview

Calorie Counter AI estimates calories from a text meal description. A language model extracts foods, quantities and units. Python validates the extraction and calculates estimates from saved USDA records. The browser and API share the same service.

<img width="1444" height="704" alt="image" src="https://github.com/user-attachments/assets/dc828c43-d85b-45e6-b1c4-4966ef802ac4" />

## Meal input and response

The recorded request `150 g cooked white rice and 100 g roasted chicken breast` returned **360.0 kcal** in local and cloud checks. Results include each matched food, its amount, source identity and estimated calories. Unsupported foods remain uncounted. An incomplete result does not mean the meal contains zero calories.

The browser uses one Message input. Follow-up questions collect missing quantities or preparation details without requiring the entire meal again. A read-only Current meal summary displays retained information.

| Message | Recorded behavior |
| --- | --- |
| `500 g chicken breast` | Requests preparation. |
| `roasted` | Retains 500 g and returns 825.0 kcal. |
| `Actually, grilled` | Changes preparation and returns 755.0 kcal. |
| `100 g` | Retains grilled preparation and returns 151.0 kcal. |
| `replace meal with 100 g cooked white rice` | Replaces chicken with rice and returns 130.0 kcal. |
| `start over` | Clears the meal draft. |

Send submits a change. A short correction can retain other confirmed fields. `replace meal with …` or `my meal is …` replaces the whole meal. See [recorded conversation checks](../reports/conversation-checks.json).

## Architecture and design tradeoffs

The [system flow diagrams](system-flow.md) illustrate meal processing and the separate training and evaluation process.

| Component | Responsibility | Benefit and limit |
| --- | --- | --- |
| Qwen3-4B-Instruct-2507 | Extract literal food phrases, amounts and units as JSON. | Handles language variation but can omit foods or change quantities. |
| Python validation | Check structure, literal food text and amounts beside their foods. | Rejects observed invented portions and changed amounts; conservative checks can reject valid wording. |
| Bundled USDA catalog | Match explicit food and preparation identities to saved source records. | Makes source values reproducible; coverage and matching remain bounded. |
| Python calculation | Convert checked portions to grams and calculate energy. | Keeps arithmetic inspectable; generic nutrition values do not measure the actual meal. |
| Conversation controller | Retain confirmed fields and route corrections or replacements. | Avoids repeated meal entry; supported interactions are bounded. |

The catalog contains 124 saved records after the December 21, 2026 expansion. [Food coverage](food-coverage.md) lists the supported groups and exact identities. Historical evaluation sets retain their original ten-record and 45-record catalogs.

The app does not search USDA live. It passes matched nutrition values directly to calculation code rather than supplying retrieved text to the model. Live lookup would add breadth along with network, identity-selection, caching and reproducibility work.

LoRA trains small added weight updates while retaining the base model. It reduces the number of trainable weights, but the adapter needs its base model and training can introduce regressions. The [design rationale](decisions.md) compares model sizes, serving options, data choices and alternatives. The alternative models were not evaluated on this meal task.

## Original training and evaluation

The dataset contained 759 training examples and 105 validation examples. The original run completed 100 updates with batch size one, less than one full pass. Validation selected update 74.

Base and adapter evaluation used identical frozen cases, prompt, greedy decoding and a 512-token output limit. Greedy decoding chooses the highest-scored next token. It reduces sampling variation but can still produce wrong answers.

| Measure | Base model | Selected update 74 |
| --- | ---: | ---: |
| Complete food, quantity and unit extraction | 12/27, 44.4% | 19/27, 70.4% |
| Strict application correctness | 14/29, 48.3% | 21/29, 72.4% |
| Food recall | 16/31, 51.6% | 27/31, 87.1% |
| Food precision | 16/30, 53.3% | 27/32, 84.4% |

Complete extraction improved by seven cases, while eight valid inputs still failed. Extraction uses 27 valid inputs; application correctness also includes two invalid-input guards. These are exact-match task scores from a small, assistant-authored set and one training seed. They do not measure calorie accuracy for arbitrary meals. [Measured results](results.md) retain the outputs and failures.

## Longer-training comparison

A separate run completed one full pass through the existing 759 examples. Validation selected update 699 before application scoring. Final update 759 was a diagnostic comparison.

| Set and measure | Original update 74 | Selected update 699 | Final update 759 diagnostic |
| --- | ---: | ---: | ---: |
| Original 29, complete extraction, ten foods | 19/27 | 21/27 | 21/27 |
| Original 29, strict application, ten foods | 21/29 | 23/29 | 23/29 |
| Additional 40, complete extraction, 45 foods | 33/40 | 37/40 | 37/40 |
| Additional 40, strict application, 45 foods | 33/40 | 37/40 | 37/40 |

All three conditions completed 69 recorded calls without generation-runtime failures. The sets use different catalogs and are reported separately. Update 699 improved aggregate totals but regressed on two original cases. Update 759 tied these totals while producing different errors. The candidate remains saved separately; it has not replaced the original serving adapter.

Two training attempts stopped with Metal Internal Errors after 63 and 89 updates. A third completed after additional runtime configuration. The exact failed local GPU operation remains unproved. [Training follow-up](training-followup.md) records failures, recovery, case-level changes and limitations. The [comparison snapshot](../reports/documentation-comparison.json) preserves counts and artifact identities.

## Observed failures and corrective changes

| Failure | Change | Remaining limit |
| --- | --- | --- |
| `50 g dry oats and 200 g whole milk` became 50 g oats and 20 g milk, yielding 201.7 rather than the checked 311.5 kcal. | An amount guard rejects the unsupported quantity and withholds the total. | Rejection does not repair extraction or detect every omission. |
| Missing amounts became invented 100 g portions. | Validate claimed quantities against the meal text. | The user must supply a supported amount. |
| `chicken breast grilled` triggered another preparation question despite an explicit method. | Seven bounded reverse-order chicken aliases. Both orders returned 151.0 kcal for 100 g using FDC 171534. | Unsupported sauce, breading and conflicting preparations remain unresolved. |
| A failed revised meal left an older draft visible. | Preserve the latest submitted draft on extraction failure and retry. | A retained draft can still fail extraction and receive no total. |

The [guard checks](../reports/guard-live-api-checks.json), [word-order checks](../reports/word-order-checks.json) and [change record](iterations.md) retain the evidence and tradeoffs. Source expansion and interface changes do not revise historical model scores.

## API and deployment

`/extract` returns model fields. `/analyze` applies validation and calculation. Both are available through the Gradio service. A client request to a running local server is:

```python
from gradio_client import Client

client = Client("http://127.0.0.1:7860")
meal = "150 g cooked white rice and 100 g roasted chicken breast"
print(client.predict(meal, api_name="/analyze"))
```

The recorded `/analyze` response is 360.0 kcal. The independent API retains a disclosed raw-weight default for unqualified chicken breast; the guided conversation requests preparation. Gradio requests use POST and an event stream. [Setup and API instructions](../README.md#api) describe the request procedure.

The original selected artifact ran on Linux with an NVIDIA L4 in SageMaker CodeEditor. All 11 transferred model files matched the Mac export by size and SHA-256. Client requests, raw HTTP and browser interaction reached a temporary HTTPS endpoint. The process stopped at 07:35 UTC on December 21, 2026, and that endpoint is offline.

The first cloud request recorded 45.54 seconds of loading. Later generation took about one to two seconds. These observations were not a controlled hardware comparison. [Cloud verification](../reports/cloud-verification.json) records the deployment and requests. Continuous remote availability has not been established.

## Limitations and further evaluation

The model can omit foods, change quantities and fail on supported names. Validation rejects some failures and can reject valid complex wording. A complete response counts all returned items without proving that every input food was found. USDA values are generic averages.

Further evaluation should include varied independently labeled meals, multiple training seeds, multi-turn corrections, ambiguous targets and recovery. A rules-only parser or another model needs the same fixed conditions for comparison. Training-data improvements need separate held-out cases. Interface usability has not been studied formally.

Software tests verify calculation, validation and session behavior. Their counts and coverage do not establish model accuracy. [Known issues](known-issues.md) documents the remaining limits.
