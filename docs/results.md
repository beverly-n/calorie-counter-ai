# Measured results

The selected LoRA improved strict extraction on a small frozen set, while introducing several rejected outputs. Live checks also exposed wrong quantities. These results do not establish general calorie accuracy.

## Training and evaluation

The base is `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`, unquantized BF16. Training completed 100 batch-one updates on the Mac with MLX 0.33.0 and MLX LM 0.32.2. This is less than one pass through the 759-example training split. The 105-example validation split selected update 74, loss 0.01526434. The final 100-update weights remain separate. See [training provenance](../reports/training.json) and [metrics](../reports/training-metrics.jsonl).

The compiled run failed after four updates with a Metal Internal Error. A fresh run completed with `MLX_DISABLE_COMPILE=1`, preserving the model, precision, data and numeric config. The exact failed GPU operation was not identified. A successful workaround does not prove a compiler defect.

Both conditions used the same frozen 29 cases, prompt, greedy decoding, 512-token output cap and BF16 representation in separate processes. Checkpoint selection did not use the trained final-test results. The frozen SHA-256 is `6bb2b962019e5a9995d25d969ed1f964725ea54b49502b5ffaf61181fb497b02`.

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

These are exact-contract measures. Application credit requires preserved food, quantity and unit fields plus expected calculation behavior. Converting 0.207 kg to 207 g gives equivalent weight but fails the strict field contract. The table is not a measured percentage of correct calories in arbitrary meals. The cases are small and assistant-authored; training used one seed.

Training helped oats/milk, slices, fractions and duplicate-food cases. It also produced misspelled banana text, invalid null food and incorrect non-meal behavior. The parser rejected four outputs. Improvements and regressions remain in the reports.

## Real API and browser checks

The portable adapter in `artifacts/lora` loaded into the localhost server. `/extract` returned correct foods and amounts for `100 g cooked white rice and 150 g roasted chicken breast`. Client `/analyze` and raw POST/event-stream calls returned the checked 377.5 kcal.

The initial 13-call live check matched only 3 expected outcomes. Six cold/warm `/analyze` calls repeated the same banana input. Separate `/extract` and raw POST banana calls also failed. Thus 3/13 is not an independent accuracy estimate. Banana calls returned `model_error` after the model wrote `baanana`. The missing-amount case extracted a wrong food phrase. There were no client transport exceptions. Five warm banana calls all failed correctness, so their timings do not support a useful-request speed claim. Separate successful protocol checks do not replace these failures.

Inspect the [retained live failures](../reports/live-api-checks.json) and [successful protocol calls](../reports/live-api-success.json).

Native Chrome interaction verified the textbox, button, source details and results. A checked rice/chicken meal returned 344.6 kcal. Unsupported rice and chicken broth remained uncounted. But `50 g dry oats and 200 g whole milk` exposed a numeric error: milk became 20 g, giving 201.7 kcal instead of the checked 311.5 kcal. The calculator correctly used the wrong extracted amount. See [open quality issues](known-issues.md).

## Software and artifact checks

GitHub Actions passed for commit `54cc274dd6849813ef3f325a3bf670d094fb7927` in run `50758431261`. The original implementation passed run `50746401497` with 86 software tests. Saved local checks recorded 98.04% coverage, passing Ruff lint and formatting. These checks validate software behavior, not model accuracy. Independent code review, fix verification, label review and result/artifact audit completed locally.

[Saved check output](../reports/software-checks.txt) and [source hashes](../reports/checked-source-hashes.json) identify the checked implementation.

The selected adapter contains 7,346,008 bytes and matches its recorded SHA-256. Actual fused weights loaded with Transformers on the Mac's CPU, with no missing, unexpected or mismatched keys and finite logits. A trained matrix differed from the base. The separate cloud report records Linux loading and remote requests for the same selected model export.

The [export/load report](../reports/main-export-transformers-check.json) records the exact selected adapter and checks.

## Linux and temporary remote access

The selected merged weights ran with Transformers on a Linux NVIDIA L4 in AWS SageMaker CodeEditor `ml.g6.xlarge`. All 11 files matched the Mac export by size and SHA-256. Remote browser, Gradio client and raw HTTP checks reached the temporary HTTPS endpoint. The cloud test used the published base commit plus a locally retained amount guard. That guard rejected observed incorrect quantity claims. The original frozen evaluation scores describe the published experiment.

The [cloud report](../reports/cloud-verification.json) records the source version, model identity, requests and shutdown. The process stopped at 07:35 UTC on December 21, 2026. The URL is offline. The model, environment and persistent storage were retained. Future remote access needs a new session and URL. Presentation delivery and funding for future hosting remain open.

The recorded requests establish behavior for their listed examples. Resource observations came from individual requests and require a controlled comparison before supporting a runtime speed claim.
