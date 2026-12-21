# A 15-minute calorie app demonstration

The goal is to explain a complete AI application, its training experiment and its measured limits. This outline uses the 2026-12-21 local results. Remote deployment and presentation delivery remain unfinished.

## Presentation timing

| Time | Show and explain |
| --- | --- |
| 0:00 to 2:00 | Describe the goal. Text goes to the model; extracted foods and amounts go to a source-based calculator. |
| 2:00 to 4:00 | Explain Qwen3 4B, LoRA and the main alternatives in [the decision matrices](decisions.md). |
| 4:00 to 7:00 | Show the frozen before/after table and one improvement plus one regression. |
| 7:00 to 10:00 | Demonstrate a counted meal, an incomplete meal and a wrong quantity. |
| 10:00 to 12:00 | Make an actual API request from a separate program. |
| 12:00 to 14:00 | Explain deployment status, source limits and the next measured improvement. |
| 14:00 to 15:00 | Take a question. |

## Explain the system

Qwen returns food phrases, quantities and units as JSON. Python checks the output and matches exact aliases to a small USDA catalog. Code converts checked portions to grams and calculates energy. The screen shows estimates and anything left uncounted.

Beverly chose model extraction plus code calculation to understand each part and locate errors. She chose Qwen3 4B to consider accuracy, speed and memory together using a popular public model. LoRA trains small added updates; Beverly chose it to understand training through small updates. The adapter requires its base model.

MLX, Gradio, the USDA snapshot, the ten-food scope and numeric experiment settings are assistant implementation defaults. Their benefits and tradeoffs are documented separately from Beverly's supplied reasons. RAG is omitted: the calculator uses exact local lookup, without asking a model to generate calories from retrieved passages.

## Show the actual experiment

The training split has 759 examples and validation has 105. The frozen final set has 29 cases. Training completed 100 batch-one updates, less than a full pass through the training split. Validation selected update 74. The Metal failure and successful no-compile workaround are recorded in [results](results.md).

| Measure | Base | Selected LoRA |
| --- | ---: | ---: |
| Food recall | 16/31 | 27/31 |
| Quantity recall with correct food | 14/31 | 26/31 |
| Unit recall with correct food | 13/31 | 25/31 |
| Complete extraction | 12/27 | 19/27 |
| Strict application correctness | 14/29 | 21/29 |
| Invalid schema or rejected food grounding | 0 | 4 |

Show the raw `oats-milk` case as an improvement. Show `non-meal` as a regression: the base returned the expected empty list, while the adapter returned invalid null food. `banana-source-size` illustrates a changed failure mode: the base was already incorrect/incomplete, while the adapter wrote `baanana` and was rejected. Both reports retain failures. Greedy decoding chooses the highest-scored next token; it does not guarantee correctness.

The scores require exact food/quantity/unit preservation, including duplicate counts. They are not general calorie-accuracy percentages. Two invalid-input guards are included only in the application denominator. The test is small and authored; one training seed does not establish generalization.

## Demonstrate successes and failures

Start the selected portable adapter using the README command. Show the input beside every returned item.

1. Enter `100 g cooked white rice and 150 g roasted chicken breast`. The recorded API check returned 377.5 kcal with correct identities and amounts. Inspect the live result before describing it as successful.
2. Enter `dry oats and 109 g whole milk`. The frozen run returned an incomplete meal with a known subtotal of 66.5 kcal. Oats had no amount. An uncounted item is not a zero-calorie item.
3. Enter `100 g rice and 100 g chicken broth`. The recorded browser check left both foods uncounted. Plain rice must not inherit the cooked-rice record, and broth must not inherit chicken breast.
4. Enter `50 g dry oats and 200 g whole milk`. The recorded browser/API run changed milk to 20 g and showed 201.7 kcal instead of the checked 311.5 kcal. This is an observed extraction error that the structural checks missed. Explain why a working calculator can still produce a wrong answer.

A complete status means the returned items were counted. It does not prove the model found every food or preserved every amount. Generic USDA values also estimate energy rather than measure the actual meal.

## Make an actual API call

An API lets another program call the same service as the screen. It does not retrain the model or call a live nutrition provider.

```python
from gradio_client import Client

client = Client("http://127.0.0.1:7860")
meal = "100 g cooked white rice and 150 g roasted chicken breast"
print(client.predict(meal, api_name="/extract"))
print(client.predict(meal, api_name="/analyze"))
```

Show the real output. The saved successful check returned 377.5 kcal. The initial live check also retained failed banana, quantity and missing-amount requests. Do not present its repeated requests as independent accuracy cases. Use the README's raw POST/event-stream example if time permits; named Gradio operations are not HTTP GET routes.

## Explain the deployment gap and next improvement

The app binds to localhost with sharing disabled. The selected adapter reloaded, and merged full weights loaded with Transformers on the Mac's CPU. Linux execution and remote access are unverified. A local API alone does not satisfy the syllabus's remote-access requirement.

Independent hosting remains the intended direction. Provider setup, funding and deployment need authorization and an actual remote-client check. AWS and SageMaker are options, not rubric mandates.

Use [open issues](known-issues.md) to explain numeric preservation, banana extraction and out-of-scope behavior. Propose improvements using separate validation data and newly frozen tests. Preserve the completed experiment rather than editing failed cases. Do not claim a grade, general accuracy, remote deployment or speed advantage.
