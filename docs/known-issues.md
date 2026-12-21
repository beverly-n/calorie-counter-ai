# Open model and deployment issues

These observations come from the December 21, 2026 local checks and temporary cloud test. Each row records an observed limitation and its remaining work.

| ID | Evidence and consequence | Status and next acceptance check |
| --- | --- | --- |
| Q1 | `50 g dry oats and 200 g whole milk` became 50 g oats plus 20 g milk. The app returned a complete 201.7 kcal estimate instead of 311.5 kcal. Structural validation does not verify every numeric claim against the input. | Open. Improve numeric preservation on separate validation data. A numeric-grounding rule must handle fractions and equivalent units. Assess changes on newly frozen cases before claiming improvement. |
| Q2 | Several banana inputs produced `baanana` or `ba`; food grounding rejected them. A supported catalog food can fail extraction. | Open. Expand independent conversational validation and inspect training coverage. Preserve the existing final-test report. Do not train on it or replace failed cases. |
| Q3 | The trained model returned null food for a non-meal and treated `ignore` as food in another case. | Open. Measure out-of-scope behavior separately. The app is not a reliable general-purpose meal parser. |
| D1 | The default CLI binds to localhost. The selected merged model passed Linux L4 and remote browser/API checks through a temporary Gradio tunnel using the published base plus a locally retained amount guard. | The cloud process stopped at 07:35 UTC on December 21, 2026. Its URL is offline. Future remote access needs a running session and newly verified URL. See the [cloud report](../reports/cloud-verification.json). |

A complete response means the extracted items were counted. It does not prove that all input foods and amounts were extracted correctly. Compare the input with the returned items. Calorie values remain generic source estimates when extraction is correct.
