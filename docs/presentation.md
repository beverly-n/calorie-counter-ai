# A 15-minute calorie app demonstration

The goal is to explain a complete AI application, its training experiment and its measured limits. This outline uses the 2026-12-21 local results. The temporary Linux deployment passed remote checks and stopped after the test. Presentation delivery remains unfinished.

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

I chose model extraction and code calculation to understand each part and locate errors. I chose Qwen3 4B to consider accuracy, speed and memory together using a popular public model. I chose LoRA to understand training through small updates. The adapter requires its base model.

MLX, Gradio, the USDA snapshot, the ten-food scope and numeric experiment settings are assistant implementation defaults. The decision notes explain their benefits and tradeoffs. RAG is omitted: the calculator uses exact local lookup, without asking a model to generate calories from retrieved passages.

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

## Explain deployment and remaining work

The default app binds to localhost with sharing disabled. The selected merged weights also ran with Transformers on a Linux NVIDIA L4 in SageMaker CodeEditor. All 11 model files matched the Mac export. Remote browser, Gradio client and raw HTTP checks reached a temporary HTTPS endpoint.

The cloud test used the published base commit plus a locally retained amount guard. That guard rejected the observed incorrect milk quantity. The [cloud report](../reports/cloud-verification.json) records the tested source and actual responses. Keep the earlier published-code failures visible when explaining what changed.

The cloud process stopped at 07:35 UTC on December 21, 2026. Its URL is offline. Another remote demonstration needs a running session and a newly checked URL. Funding for future hosting and presentation delivery remain open.

Use [open issues](known-issues.md) to explain numeric preservation, banana extraction and out-of-scope behavior. Propose improvements using separate validation data and newly frozen tests. Preserve the completed experiment rather than editing failed cases. Describe the completed deployment as a temporary test and identify the source version it used. Keep accuracy and speed claims tied to the saved measurements.
