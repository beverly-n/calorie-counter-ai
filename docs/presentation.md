# How Calorie Counter AI works

Calorie Counter AI estimates calories from a written meal description. A language model reads the foods and amounts. Python checks those details and calculates an estimate using saved food records from the United States Department of Agriculture, or USDA. The app shows which foods were counted and explains anything it could not count.

<img width="1444" height="704" alt="Calorie Counter AI browser interface" src="https://github.com/user-attachments/assets/dc828c43-d85b-45e6-b1c4-4966ef802ac4" />

## What a user can do

A recorded request for `150 g cooked white rice and 100 g roasted chicken breast` returned 360.0 kcal, or dietary Calories, in local and cloud checks. The result includes matched foods, weights, source records and item estimates. This is an estimate based on average food data, not a measurement of the actual meal.

The browser has one Message input for meal descriptions, follow-up answers and corrections. The Current meal summary shows the information the app has retained. This example illustrates the conversation:

| Message | What the app does |
| --- | --- |
| `500 g chicken breast` | The app asks how the chicken was prepared. |
| `roasted` | The app retains the 500 g amount and returns 825.0 kcal. |
| `Actually, grilled` | The app changes the preparation to grilled and returns 755.0 kcal. |
| `100 g` | The app keeps the grilled preparation, changes the amount and returns 151.0 kcal. |
| `replace meal with 100 g cooked white rice` | The app replaces the chicken with rice and returns 130.0 kcal. |
| `start over` | The published interface clears the meal draft. |

Send submits the message. A short correction can preserve other meal details. An explicit replacement discards the previous meal. These interactions have a limited supported grammar; they do not establish unrestricted conversational understanding. [Recorded conversation checks](../reports/conversation-checks.json) include successful requests and failures.

## How the app turns text into calories

Qwen3-4B-Instruct-2507 is the language model. It returns food names, amounts and units in JSON, a text format that programs can read. Python checks the format and verifies that the food and claimed amount appear in the meal description. It rejects some invented foods and changed amounts before calculating a result.

The model does not choose calorie values. Python matches accepted food names to a bundled USDA catalog with 124 records. It converts supported portions to grams, multiplies each weight by its source calories per 100 g and adds the results. For example, 150 g of cooked white rice at 130 kcal per 100 g contributes 195 kcal.

The catalog is stored with the app, so requests do not search USDA or call a nutrition service. This makes the source values inspectable and avoids request-time network failures. The tradeoff is limited coverage. A record for one preparation cannot silently stand in for a different preparation. Added foods require grams or kilograms unless a household measure has been checked against the source. [Food coverage](food-coverage.md) explains those limits.

The browser and API use the same extraction and calculation service. An API is a way for another program to request a result. The browser adds session-specific meal memory and follow-up questions. The [system diagrams](system-flow.md) show meal processing and the separate training process. [Design decisions](decisions.md) explain the alternatives and tradeoffs.

## What training changed

The project uses LoRA, a method that trains a small set of weight changes while retaining the original model. The saved changes are an adapter, which needs the matching base model to run. Training used 759 examples, with another 105 examples reserved for validation. Validation helps choose a saved training state before final testing.

The original run completed 100 updates with one training example per update, less than one full pass through the data. Validation selected update 74. The app uses that adapter.

The base model and selected adapter were tested on identical frozen cases. A frozen set keeps its inputs and expected answers fixed so comparisons use the same questions. Both models used greedy decoding, which chooses the highest-scored next piece of text at each step, and a limit of 512 generated tokens. Tokens are the pieces of text a model processes and produces. This reduces random variation but does not guarantee correct answers.

| Measure | Base model | Selected update 74 |
| --- | ---: | ---: |
| All food names, amounts and units matched the expected answer. | 12 of 27 meals, or 44.4% | 19 of 27 meals, or 70.4% |
| The full application result matched the strict expected behavior. | 14 of 29 requests, or 48.3% | 21 of 29 requests, or 72.4% |
| The model found an expected food occurrence. | 16 of 31 occurrences, or 51.6% | 27 of 31 occurrences, or 87.1% |
| A returned food occurrence matched an expected occurrence. | 16 of 30 returned occurrences, or 53.3% | 27 of 32 returned occurrences, or 84.4% |

Complete extraction improved by seven meals, while eight valid meals still failed. Application scoring includes two invalid inputs that must be rejected without calling the model. The scoring rules require exact expected fields; even an equivalent kilogram-to-gram conversion can fail the strict rule.

These scores do not mean calorie estimates are 70.4% accurate on arbitrary meals. The evaluation is small, assistant-authored and based on one training seed, a setting that controls some training randomness. The original comparison used a ten-food catalog. Adding more catalog foods does not change its historical scores. [Measured results](results.md) retains the expected answers, raw outputs and failures.

## What happened with longer training

A separate run completed 759 updates, one full pass through the existing training data. Validation selected update 699 before application scoring. The final update 759 was tested as an additional comparison rather than used to choose the checkpoint.

| Evaluation | Original update 74 | Selected update 699 | Final update 759 |
| --- | ---: | ---: | ---: |
| All extraction fields matched on the original set, using ten foods. | 19 of 27 | 21 of 27 | 21 of 27 |
| The application result matched on the original set, using ten foods. | 21 of 29 | 23 of 29 | 23 of 29 |
| All extraction fields matched on the additional set, using 45 foods. | 33 of 40 | 37 of 40 | 37 of 40 |
| The application result matched on the additional set, using 45 foods. | 33 of 40 | 37 of 40 | 37 of 40 |

Each condition completed 69 evaluated requests without a generation-runtime failure. That means the runs did not stop because model generation crashed. It does not mean every answer was valid or correct. The two input-error cases were rejected without generation.

Update 699 improved the totals but made two original cases worse. Update 759 reached the same totals with different errors. The larger catalog in the additional set also means the two sets must be reported separately. The candidate remains saved separately and has not replaced the app's update-74 adapter.

Two training attempts stopped with errors from Metal, the Mac GPU runtime, after 63 and 89 updates. A third completed after runtime configuration changes. The exact failed GPU operation remains unidentified. [Training follow-up](training-followup.md) records the failures, recovery and individual case changes.

## Which failures led to changes

The model changed `200 g whole milk` to `20 g` in a meal with oats. Python calculated correctly from those wrong fields, producing 201.7 kcal instead of the checked 311.5 kcal. An amount guard was added to reject unsupported quantities and withhold the total. The guard also rejects invented 100 g portions when no such amount appears in the input. It does not repair the model's answer or find every omitted food.

The phrase `chicken breast grilled` triggered another preparation question even though the cooking method was explicit. Seven accepted reverse-order chicken names were added. Recorded requests for both word orders returned 151.0 kcal for 100 g from the same USDA record. This fixes those specific names without establishing that all word orders work.

A failed revised meal could leave an older draft visible. The conversation retains the submitted draft on extraction failure and retry so the summary shows what was actually submitted. A visible draft can still fail extraction and receive no total.

A separate validator defect remains open. For `100 g banana and 200 g banana`, correct model rows pass in source order but fail when reversed. The validator associates repeated names with text positions before comparing amounts. [Known issues](known-issues.md) records this defect alongside banana, egg, braised-chicken and other extraction failures. [The change record](iterations.md) explains the corrections and their limits.

## How other programs can call the app

Gradio exposes `/extract` for validated food details and available raw model output. `/analyze` adds catalog matches, weights, estimates and reasons for uncounted foods. A program can call a running local server with:

```python
from gradio_client import Client

client = Client("http://127.0.0.1:7860")
meal = "150 g cooked white rice and 100 g roasted chicken breast"
print(client.predict(meal, api_name="/analyze"))
```

That meal returned 360.0 kcal in recorded checks. Gradio uses a submitted request followed by an event stream that supplies the result. [The API instructions](../README.md#api) include raw HTTP examples and response details.

The independent API and guided browser conversation differ when chicken-breast preparation is missing. The conversation asks for preparation. The `/analyze` API can assume raw weight for an explicit gram or kilogram amount and labels that assumption. Callers should provide preparation when they know it.

## Where the model ran

Training and local serving used an Apple Silicon Mac. For Linux testing, the selected adapter was combined with its base weights and transferred to an AWS SageMaker environment with an NVIDIA L4 GPU. All 11 transferred files matched the Mac export by size and checksum. Transformers loaded the combined model, and browser, API-client and raw HTTP requests reached it through a temporary public HTTPS link.

The first cloud request recorded 45.54 seconds of model loading. Later generation took about one to two seconds. These are observations from selected requests, not a controlled comparison of Mac and cloud speed.

The cloud process stopped after verification, and that endpoint is offline. The test link had no application login and depended on a running process. This demonstrates temporary remote access, not continuous service availability. [Cloud verification](../reports/cloud-verification.json) records the environment, requests and shutdown evidence. [The README](../README.md) provides setup and deployment instructions.

## What the results do and do not establish

The project demonstrates model adaptation, a checked nutrition catalog, an API and a browser conversation. It also shows why a working calculation is insufficient when the model supplies wrong food details.

A complete response means all returned foods were counted. It does not prove that the model found every food or preserved every detail. Unsupported foods remain uncounted. If part of a meal cannot be counted, the app withholds the full total and shows the known subtotal. Missing values do not mean zero calories. Even a correct extraction uses generic USDA averages rather than measuring the actual meal.

Further evaluation needs more varied independently labeled meals, repeated training runs, multi-turn corrections, ambiguous targets and recovery after errors. Other models or a rules-only parser need the same fixed conditions for a fair comparison. No formal usability study has been completed. Software tests check the calculation, validation and conversation code; their counts and coverage do not measure general model accuracy.
