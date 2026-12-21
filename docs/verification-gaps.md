# Shared-link behavior and gaps

On 2026-12-21, 23 selected checks through the existing shared HTTPS endpoint passed their stated expectations. These included typo recovery, both chicken word orders, amount and preparation changes, mixed-meal corrections, full replacement, typed reset, ambiguous pork, unsupported cups, missing amounts, unknown foods, sauce modifiers and separate session drafts. Cases expecting no total count as passing when the app withholds it; this is not a 23/23 model extraction score.

The local suite passed 709 tests with 98.46% source coverage. Ruff lint and formatting passed. [Raw endpoint requests](../reports/shared-link-verification.json) retain every input, response and acceptance condition. The Prove It Works principle led to checking the shared endpoint and native browser, rather than treating local unit tests as remote behavior proof.

## Message and Current meal

Message is editable text awaiting Send or Enter. Current meal is the controller's retained full draft. A short reply such as `raw` can produce a full summary such as `200 g raw chicken breast`; these strings should differ. Typing a revised amount without submitting leaves the existing summary and estimate visible. Native Chrome confirmed 100 g/151.0 remained while 200 g was unsent, then changed to 200 g/302.0 after Send.

A rejected edit can leave retained meal details. A model error can show an attempted draft without a usable total. The summary is not proof that extraction succeeded. The latest status and returned items must also be checked. An explicit unsent-change indicator and clearer draft/status wording would reduce confusion; they are proposed improvements, not implemented behavior.

## Open issues

| Priority | Finding and evidence | Acceptance condition for a follow-up |
| --- | --- | --- |
| High | Initial extraction can omit an input food and still receive a complete total. A synthetic model returned only rice for rice plus chicken; the service returned complete, 130.0 kcal. This demonstrates a validation gap, not a Qwen failure observed during these 23 requests. See `.audit/shared-link-verification/omission-demonstration.json`; `domain.py` validates returned mentions and calculates completeness from those rows. | An omitted food or unresolved clause cannot silently receive an apparently complete whole-meal total. Test mixed meals and preserve legitimate language support. |
| Medium | Native Chrome confirmed the Chatbot Clear icon hides the chat while preserving controller state, Current meal and estimate. A subsequent correction restored earlier history. `app.py` registers no Clear-to-reset callback. | Remove the misleading Clear control or make it reset chat, state, summary and results together. The typed reset commands were subsequently removed at the user’s request; this row records the earlier verification stage. |
| Medium | Message can contain an unsent edit while the estimate still describes the retained draft. A short reply and full draft also intentionally differ. | Clearly mark unsent changes and identify which draft the displayed estimate describes. Preserve one input. |
| Medium | Typo correction by the model can be rejected as an unsupported literal change. The observed `chciken` input became `chicken` and received a model error. Turkey can lose `only` and remain incomplete. | Clarification makes recovery understandable without silently selecting a different food identity or weakening amount checks. |
| Scope limit | 124 source-checked records do not imply unrestricted food support. The additions require grams or kilograms. Cooking method, cut, fat percentage and modifiers affect matches. | Keep unresolved foods and unverified portions explicit; assess model reliability separately from source correctness. |
| Scope limit | Browser sessions have separate drafts, not account-backed synchronization. The temporary endpoint needs a running host and tunnel. A shared URL does not promise persistence or uptime. | State deployment duration and persistence limits; verify the endpoint before the presentation. |

These findings remain open. No application source was changed during this verification. Do not describe the app as fully reliable because the selected checks passed.

## Verification limits

Native Chrome and HTTPS clients ran on this computer. Separate API sessions were exercised, but a second physical computer was not controlled. Mobile layout, sustained concurrent load, rapid overlapping submissions, reconnects and host sleep/restart were not verified. Local source hashes in the report identify the inspected tree, not an authenticated remote build.

The next follow-up should address the misleading Clear behavior and unsent-edit display, then test omitted-food detection with separate validation cases. Preserve the original frozen evaluations and retained failures.


## Later extraction fix, December 21

The historical verification above predates the constrained serving retry. The later [input checks](input-reliability.md) record the mixed-meal JSON fix and selected common inputs. Clear behavior, unsent-change display and omitted-food detection remain separate open gaps. Typed reset commands remain removed at Beverly's request.
