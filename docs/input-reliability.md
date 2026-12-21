# Common-input verification, December 21, 2026

A valid request, `100 g chicken breast grilled and 100 g cooked white rice`, failed because the model split the rice quantity across lines as `10` and `0`. The strict parser correctly rejected that JSON. A formatting instruction alone did not fix it. A plain retry also left supported banana and egg portions failing.

Serving now makes at most one constrained second attempt when the first extraction fails validation. The same model re-extracts the original meal. The retry limits food names and units to wording present in that input; Python still validates quantities, food occurrences and units before calculating calories. It does not join broken numbers or substitute a handwritten meal parser. Both raw attempts and the first validation error remain available in the response.

This improves selected supported requests while keeping rejected output inspectable. It adds a dependency, tokenizer preprocessing and generation latency. Constraints cannot prove semantic correctness or detect every omitted food. The model, adapter, training prompt and original frozen evaluation remain unchanged. Evaluation is single-attempt by default; these serving checks are a separate experiment.

The [raw common-input report](../reports/common-input-verification.json) records expected USDA IDs, gram amounts and totals, alongside actual shared-endpoint responses. Cases cover food order, compact units, kilograms, fractions, household portions, multiple and repeated foods, punctuation, newlines and conversational wording. Separate safety cases require no total for vague amounts, unsupported foods or ambiguous identities. Withholding a total is a safety outcome, not proof of a helpful clarification.

The final correction checks cover missing preparation, a revised full meal, changing one food while retaining another, explicit full replacement, and compact banana and egg portions. Raw correction evidence is retained locally in `.audit/mixed-meal-json/final-flows.json`.

Known limits remain: the Chatbot Clear icon can hide history while retaining the meal; an unsent Message edit can differ from the calculated Current meal; omitted-food detection is incomplete; typos and unsupported measures may still require clarification. No second physical computer, mobile usability, sustained load or always-on hosting claim is made. The shared HTTPS API was exercised; a final native browser check was interrupted by active Chrome interaction. The Transformers constraint adapter has unit coverage but was not exercised with actual model weights in this run.


Final selected checks: 29/29 supported meals matched the expected USDA identities, grams and totals; 10/10 vague or unsupported requests received no total; 9/9 correction and compact-portion checks passed. The integrated software suite passed 749 tests with 98.58% source coverage. Ruff lint, formatting and diff checks passed. These are selected acceptance checks, not a population accuracy estimate.
