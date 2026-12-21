# Errors, changes and tradeoffs

This record documents model errors, validation changes, source coverage and interaction behavior measured on December 21, 2026. [Design rationale](decisions.md), [measured results](results.md) and the [technical overview](presentation.md) describe the system and its evaluation.

## What the results showed

The prepared dataset contained 759 training examples and 105 validation examples. The original run completed 100 updates with batch size one, less than one full training pass. Validation selected update 74. The base model and selected adapter used the same frozen cases, prompt, greedy decoding, 512-token output cap and original ten-food catalog.

| Measure | Base model | Selected update 74 |
| --- | ---: | ---: |
| Complete food, quantity and unit extraction | 12/27, 44.4% | 19/27, 70.4% |
| Strict application correctness | 14/29, 48.3% | 21/29, 72.4% |
| Food recall | 16/31, 51.6% | 27/31, 87.1% |
| Food precision | 16/30, 53.3% | 27/32, 84.4% |

Training improved complete extraction by seven cases. Eight of the 27 valid inputs still failed complete extraction. Strict application correctness also includes two invalid-input guards, so its denominator is 29.

These are exact-match task scores. They do not mean arbitrary calorie estimates are 70.4% accurate. The evaluation is small and assistant-authored, and training used one seed. [The original reports](results.md#training-and-evaluation) retain improvements and regressions unchanged. Generic USDA values also estimate an average food rather than measure the actual meal.

The trained model still misspelled foods, omitted items and changed quantities. For example, `50 g dry oats and 200 g whole milk` became 50 g oats plus 20 g milk. Python correctly calculated from those wrong fields, producing 201.7 kcal instead of the checked 311.5 kcal. This showed why correct arithmetic and passing software tests were insufficient.

The design continued to use Qwen for extraction and Python for nutrition lookup and calculation. That separation made the faulty step visible. Moving calorie arithmetic into the model would make those responsibilities harder to inspect; a rules-only parser would require separate evidence about varied language. Neither alternative was tested as a replacement.

## Expected versus observed behavior

| Expectation | Observation |
| --- | --- |
| Training would improve extraction. | Frozen scores improved, with errors and regressions retained. |
| Explicit quantities would stay unchanged. | The model changed 200 g whole milk to 20 g. |
| Missing quantities would trigger clarification. | The model invented 100 g each for some rice and a piece of chicken. |
| Supported food names would remain recognizable. | Banana became `baanana` or `ba`; braised chicken became `bailed chicken breast`. |
| Equivalent word orders would preserve meaning. | `chicken breast grilled` initially missed an exact catalog alias. |
| A full revised meal would replace the intended draft. | Routing initially rejected the revision and left an older meal visible. |
| The screen would make editing understandable. | Competing inputs and an input-looking summary caused confusion. |

## Changes driven by model and data failures

| Observation | Change and reason | Benefit | Cost or remaining limit |
| --- | --- | --- | --- |
| The initial compiled training run stopped with a Metal Internal Error. | A fresh run used `MLX_DISABLE_COMPILE=1` and preserved the numeric experiment settings. | The 100-update experiment completed. | The exact failed GPU operation remains unidentified. Success with a workaround does not prove a compiler defect. |
| The model invented amounts or changed an explicit quantity. | Validate each claimed amount and unit beside its food in the source text; reject unsupported claims. | The observed milk and invented-portion errors no longer receive a complete calorie total. | Conservative validation can reject valid phrasing. It does not repair raw model output or detect every omission. |
| Instructions asked for preparation that the small catalog did not cover. | Expand checked food records from ten to 45, including explicit chicken preparations. | More food identities have a nutrition record and reproducible calculation. | Source verification is separate from extraction accuracy. Braised chicken still became `bailed chicken breast` in live calls. |
| Plain chicken breast left the raw/cooked basis unclear. | The conversation asks for preparation. The independent `/analyze` API retains its disclosed raw-weight default. | The conversation lets the user choose the weight basis rather than assuming it. | Clarification takes another turn. The API and conversation policies must remain distinct in documentation. |

The [training results](results.md#training-and-evaluation), [guard rechecks](../reports/guard-live-api-checks.json), [source report](../reports/catalog-source-check.json) and [chicken requests](../reports/chicken-verification.json) support these observations. The [longer-training follow-up](training-followup.md) records a separate experiment and its recovery attempts. More updates alone do not establish better application answers.

## Completed longer-training comparison

A separate run completed 759 updates through the existing training data. Validation selected update 699 before application scoring. Its validation loss was about 0.005595, compared with about 0.013799 at the final update 759. Two attempts stopped with Metal Internal Errors after 63 and 89 updates. A third completed with additional runtime configuration. The exact local GPU failure remains unproved.

All three comparison conditions completed 69 recorded case calls, exited successfully and had no generation-runtime failures. The [comparison snapshot](../reports/documentation-comparison.json) records case, catalog and adapter hashes. The sets below have different catalogs and must remain separate.

Original frozen cases, ten-food catalog:

| Measure | Original update 74 | Validation-selected update 699 | Final update 759 diagnostic |
| --- | ---: | ---: | ---: |
| Complete extraction | 19/27 | 21/27 | 21/27 |
| Strict application correctness | 21/29 | 23/29 | 23/29 |

Additional cases, frozen 45-food catalog:

| Measure | Original update 74 | Validation-selected update 699 | Final update 759 diagnostic |
| --- | ---: | ---: | ---: |
| Complete extraction | 33/40 | 37/40 | 37/40 |
| Strict application correctness | 33/40 | 37/40 | 37/40 |

The update-699 candidate improved strict correctness by two cases on the original set and four on the additional set. Aggregate improvement can hide regressions, so the [follow-up](training-followup.md) retains case-level changes. Update 759 tied the exact-match totals but produced different raw errors and counts. It was a diagnostic comparison, not the checkpoint-selection rule. Lower validation loss alone did not establish these application results.

These comparisons use frozen conditions rather than later live app changes. They do not replace the historical base-versus-update-74 experiment or establish general calorie accuracy. This write-up does not claim that the serving adapter changed. See the [original-set outputs](../reports/longer-training-evaluation/new-original29.json) and [additional-set outputs](../reports/longer-training-evaluation/new-additional40.json) for the selected candidate.

## Conversation and layout changes

The first interface processed a full meal independently on each submission. Missing details required rewriting and resubmitting it. Follow-up questions preserve the meal while collecting missing amounts and preparation details, such as raw or roasted.

The implementation keeps a meal draft and confirmed fields for each browser session. Qwen extracts initial descriptions and completed revised drafts. Python applies short corrections, asks one question at a time and calculates from checked food records. An alternative was asking Qwen to rewrite the whole conversation after every reply. That approach was not evaluated; the controller approach limits unrequested changes but needs explicit routing, state and validation.

| Problem or feedback | What changed and why | Benefit | Tradeoff |
| --- | --- | --- | --- |
| Message and a separate meal editor offered competing ways to change the same meal. Both inputs could change the same meal. | Keep one Message input for meals, answers and revisions. | There is one place to type and submit changes. | The app must distinguish a short correction from a full replacement. |
| A complete revised description was rejected as a short correction, leaving the original draft visible. | Recognize full descriptions and support explicit `replace meal with …` or `my meal is …` replacements. Keep the latest submitted draft on extraction failure and retry. | A rejected model output does not restore an older meal. | Automatic recognition is bounded. Explicit replacement wording handles other revisions. |
| `500 g raw chicken breast` after roasted chicken was parsed as an amount with the invalid unit `g raw`. | Recognize an exact food-and-amount replacement before stripping the old food label; validate units against the selected food. | The observed replacement returned raw chicken at 600.0 kcal without corrupting the draft. | This is a supported correction grammar, not unrestricted conversational understanding. |
| A correction could be misrouted while another food was awaiting an answer, or could target a duplicate food name. | Preserve valid answers to the pending question; route explicit interruptions and ask which item when ambiguous. | Confirmed foods and amounts remain available across clarifications. | More interaction paths need separate behavior checks. |
| A late result could write into editable fields while a newer message was being prepared. | Keep the draft owned by session state and leave Message unchanged when a result finishes. | A response does not erase newer text in Message. | Sent text remains in the box for editing or replacement. |
| The summary looked like another input. Removing it would also hide the meal retained after short replies. | Keep a visible **Current meal** heading with unboxed, read-only text. | Users can compare the interpreted meal with the result and distinguish it from Message. | The summary repeats some information from the conversation, but exposes retained preparation and amounts. |
| A large supported-foods panel added another control to the conversation layout. | Remove the panel. Give examples and preparation or unit choices in the relevant follow-up. | Users receive guidance when a detail is missing. | The whole catalog is less discoverable from the screen; coverage is still limited to saved records. |
| A separate reset control duplicated an action available through Message. | Accept `new meal` or `start over` in Message. | Clearing remembered foods uses the same input. | Reset wording must be explained because the button no longer advertises it. |

These changes respond to observed interaction problems. They have not undergone a formal usability study. Their intended benefits should not be presented as measured user-satisfaction results.

## What a result change means

Typing a change does not recalculate. **Send** submits it. A short amount correction preserves confirmed preparation: changing 500 g of grilled chicken breast to 100 g changes the checked estimate from 755.0 to 151.0 kcal. The Current meal summary shows that grilled preparation was retained. To change preparation, state it; to discard the old meal, use an explicit full replacement or reset.

The [recorded real-model conversation checks](../reports/conversation-checks.json) include roasted chicken at 825.0 kcal, a raw replacement at 600.0 kcal, full replacement with rice at 130.0 kcal, reset and separate-session behavior. They also retain failures. The mixed meal `150 g cooked white rice and 200 g grilled chicken breast` produced a quantity error and no total. Retry kept that revised draft and failed again. A corrected full description of 150 g rice and 100 g roasted chicken then returned 360.0 kcal through the same Message input.

Keeping the latest draft is a state-management improvement. It does not make a failed extraction correct. Likewise, a larger catalog, more software tests and a redesigned conversation do not change the original frozen model scores. Model, catalog, validation and interaction changes need separate comparisons.

## Word-order matching and its limit

The [known issues](known-issues.md) retain wrong amounts, misspelled foods, omissions, unsupported food identities and deployment limits. The word-order case `chicken breast grilled` exposed another exact-alias gap despite an explicit preparation. Seven exact reverse-order chicken aliases were added to the runtime catalog map, preserving the source records and literal extracted phrase. [Actual Qwen checks](../reports/word-order-checks.json) returned 151.0 kcal for both `100 g grilled chicken breast` and `100 g chicken breast grilled`. Extra sauce, breading and conflicting preparations remain unresolved. This handles those explicit aliases rather than sorting arbitrary words.

This was a matching fix, not retraining. Both word orders resolved to USDA FDC 171534. The historical 45-record expansion improved source coverage without establishing better language understanding.

## Further evaluation and improvements

The following improvements have not been implemented or evaluated:

- Evaluate ordinary wording, including typos, word order, missing preparation, multiple foods, unsupported modifiers and corrections after errors.
- Build an independently labeled multi-turn evaluation. Score retained fields, correction targets, unnecessary questions, failure recovery and final responses separately.
- Compare a simple parser or another model under the same fixed conditions. Additional training seeds would help assess variability. Keep test cases out of training and checkpoint selection.
- Improve weak food, amount and preparation examples using separate held-out wording. Normalize equivalent phrases without discarding sauce, breading or preparation modifiers.
- Ask unfamiliar users to submit, correct, replace and reset meals. No formal usability study has been conducted.
- Expand food coverage with checked identities. Live lookup adds network, caching, identity-selection and reproducibility work.

The paired checkpoint comparison is complete. Broader model, conversation and usability studies remain future work.

Remote browser and API access were verified during a bounded Linux test. That endpoint is offline after shutdown. Remote access requires a running session and a verified URL.


## December 21 food-group expansion

The catalog expanded from 45 to 124 saved records, with 79 additions across beef, pork, other proteins, produce, grains and starches, dairy, nuts and fats. The previous 45 records remain unchanged. [Food coverage](food-coverage.md) lists the groups and links exact source identities.

The implementation extends the pinned USDA catalog instead of adding a live lookup. This keeps source checks reproducible and calculations inspectable. The tradeoff is bounded coverage and specific names for cuts and preparations. New records accept grams or kilograms; unverified household portions remain unsupported. Conversation suggestions help users select a saved identity while preserving their amount. They do not silently resolve ambiguous foods.

Independent source and behavior reviews passed. The full suite passed 709 tests with 98.46% source coverage. These checks validate catalog data and application behavior. Selected live model checks are recorded separately; this expansion does not change the original frozen accuracy scores or the serving adapter.


The eight selected live requests covered one addition per group. Seven matched the expected USDA record and 100 g total. `100 g raw turkey breast meat only` produced `raw turkey breast meat`, dropping `only`; exact matching left it uncounted. This is a retained extraction failure, not missing source data. See [raw requests](../reports/food-groups-live-checks.json). A native browser check also returned 143.0 kcal for 100 g roasted lean pork tenderloin.
