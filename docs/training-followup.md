# Longer training and GPU recovery

The first LoRA experiment completed 100 updates on a prepared set of 759 training examples. With a batch size of one, this covered less than one full pass. Validation selected the adapter saved after update 74. The original training and evaluation reports remain the record of that experiment.

## Current experiment

A separate run completed 759 updates to cover the existing training set once. The set contains 604 examples from TASTEset and 155 assistant-authored examples. Another 105 examples are reserved for validation. This experiment increased training exposure while preserving the data, model revision, BF16 precision, seed, and LoRA settings.

The training wrapper's initial 100-update ceiling was removed. It accepts positive integer update counts and retains 100 as its default. A regression check reproduced the rejection of 759 before the change and passed afterward. The pre-run software suite passed all 211 tests.

Validation selected update 699 with loss 0.00559478. The final 759-update weights had validation loss 0.01379866. The paired application comparison is complete. The [follow-up report](../reports/longer-training.json), [all training metrics](../reports/longer-training-metrics.jsonl), and [per-case evaluation reports](../reports/longer-training-evaluation/) retain the measured results. Raw GPU failure logs remain in the workspace verification evidence.

After the README's local setup and data preparation, the same full-pass settings can be requested with the original LoRA configuration and an empty output directory:

```sh
MLX_DISABLE_COMPILE=1 AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1 \
  uv run calorie-counter train --model "$MODEL_PATH" \
  --data data/prepared --output adapters/full-pass-759 --iters 759
```

## GPU failures and recovery

Two attempts stopped with a Metal command-buffer Internal Error. The first stopped after 63 completed updates. Restoring the original validation and save interval still failed after 89 completed updates. Both attempts had graph compilation disabled with `MLX_DISABLE_COMPILE=1`.

An upstream MLX maintainer identifies the same error signature with a GPU interactivity/timeout condition and documents `AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1`. A fresh third attempt added that variable to its process environment and completed all 759 updates. It preserved the failed logs and used a separate output directory. The exact failed local GPU operation and root cause remain unproved.

## Measured quality

Validation loss selected update 699 before application testing. All three adapters received the same fixed cases, frozen source, prompt, and greedy generation settings. The original 29 cases used their original ten-food catalog. Forty additional cases used a frozen 45-food catalog. Comparisons within each column therefore hold the catalog constant. These scores do not describe later changes to the live app.

| Adapter | Validation loss | Exact extraction, original | Strict application, original | Strict application, additional |
| --- | --- | --- | --- | --- |
| Original selected update 74 | 0.01526434 | 19/27 | 21/29 | 33/40 |
| New validation-selected update 699 | 0.00559478 | 21/27 | 23/29 | 37/40 |
| Final update 759, diagnostic only | 0.01379866 | 21/27 | 23/29 | 37/40 |

Each condition completed 69 actual model calls with zero generation runtime failures. Schema and extraction failures remain in the scores. Exact extraction excludes two input-error cases in the original set. Strict application scoring also requires the expected extracted items, so an equivalent kg-to-g conversion fails that strict measure even when its calorie total is correct.

The selected adapter improved four original cases, including eggs and peanut-butter identity, but regressed on two. It merged `dry oats and 109 g whole milk` into one food and omitted the explicit `serving` unit from chicken. Both regressions were rejected by the application instead of producing a complete total. On the additional cases, it fixed four food-identity cases and introduced no strict-score regressions. Remaining failures include non-meal requests, instruction-like inputs, a literal banana/plural mismatch, and source-unit preservation. No incorrect complete calorie total was observed in these 69 cases for any of the three conditions. This is limited test evidence, not a general safety guarantee.

The final 759-update adapter tied the selected adapter's aggregate scores but failed different original cases. It remains a fixed diagnostic, not a replacement selected using test results. The selected 699-update candidate is saved separately; the original serving adapter remains unchanged. Its aggregate improvement supports further evaluation, while the two regressions need attention before switching the application.

The additional labels were independently checked and frozen before candidate generation. They had no normalized exact overlap with training, validation, or the original cases and did not select the checkpoint. However, they were assistant-authored, partly repetitive probes. One seed and these small sets cannot establish broad real-world accuracy.

## Findings and next steps

| Discovery | Evidence | What it means | Next improvement |
| --- | --- | --- | --- |
| More exposure helped this experiment | Strict application: 21/29 → 23/29; additional probes: 33/40 → 37/40 | One full pass is more promising than the short pilot on these cases | Evaluate more varied, independently labeled meals and repeat with other seeds |
| More updates did not keep lowering validation loss | Selected update 699: 0.00559; final 759: 0.01380 | The last weights are not automatically the best; application scores tied despite different losses | Preserve validation-based selection and examine task quality alongside loss |
| Aggregate improvement hid regressions | Two previously correct original cases failed at update 699 | A higher total score does not mean every behavior improved | Add training/validation coverage for missing amounts, mixed meals and unsupported serving units; keep final tests separate |
| The local runtime needed recovery | Attempts stopped at 63 and 89 updates; the fresh third attempt completed 759 with the added AGX variable | Working process settings matter for repeatability; the precise failure cause remains unknown | Record versions/environment and save optimizer/iterator state for reliable continuation |
| Better extraction does not prove better nutrition estimates | No wrong complete totals observed in these probes; USDA values remain generic averages | These results measure bounded software/model behavior, not individual dietary accuracy | Expand realistic evaluation and keep uncertainty visible |

## Possible improvements

- Plan a short pilot and a full training pass as explicit stages. Report the number of examples available, completed updates, and selected update separately.
- Check runtime compatibility early and record working environment settings. Keep failed attempts, separate outputs, and versioned configurations.
- Support recovery with saved optimizer and data-iterator state if exact continuation is needed. Loading adapter weights alone does not restore that state.
- Review labels and add varied examples for weak food identities, amounts, and preparation details. Keep independent validation and final application cases separate.
- Compare actual application answers alongside validation loss. Repeat promising results across additional seeds and more realistic meals before making broader accuracy claims.
