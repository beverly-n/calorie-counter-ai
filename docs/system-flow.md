# System flow

## How a meal becomes an estimate

Qwen extracts the meal fields. Python checks those fields and uses saved USDA records to calculate calories.

```mermaid
flowchart TD
    A["The user describes a meal."] --> B["Qwen extracts foods, amounts and units."]
    B --> C["Python validates fields and matches saved USDA records."]
    C -->|Accepted items| D["Python converts portions and calculates calories."]
    D --> E["The app shows estimates and unresolved items."]
    C -->|Missing or rejected details| E
```

The conversation asks for missing details and retains confirmed fields. A rejected extraction can receive no total. The amount guard rejects unsupported claims; it does not repair the model's output or detect every omitted food.

Nutrition lookup reads the bundled catalog. The app performs no live USDA search and uses no retrieval-augmented generation. See the [design rationale](decisions.md) and [recorded conversation checks](../reports/conversation-checks.json).

## How training and evaluation stay separate

LoRA adds trainable weight updates to the base model. Validation chooses a checkpoint before frozen application cases measure its behavior.

```mermaid
flowchart TD
    A["759 training examples supply extraction targets."] --> B["LoRA training saves candidate adapters."]
    B --> C["105 validation examples select the checkpoint."]
    C --> D["Separate frozen cases measure application behavior."]
    D --> E["Reports retain gains, regressions and failures."]
```

The original 100-update run selected update 74. The 759-update follow-up selected update 699 by validation loss. Update 699 remains saved separately; the app retains the original update-74 adapter. Frozen application scores did not select the checkpoint or trigger a serving-model replacement.

The original 29 cases use a ten-food catalog. The additional 40 probes use a 45-food catalog. Their scores remain separate from each other and from the expanded 124-record app catalog. See [training follow-up](training-followup.md) and the [completed comparison](../reports/documentation-comparison.json).
