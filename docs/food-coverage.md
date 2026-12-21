# Food coverage

The saved catalog contains 124 USDA records. The December 21 expansion added 79 records while preserving the previous 45. These are specific food identities, not every possible food or recipe.

| Added group | New records | Examples |
| --- | ---: | --- |
| Beef | 6 | Raw and grilled tenderloin, ribeye and top sirloin cap; specified cuts and trimming |
| Pork | 8 | Tenderloin, center-loin chops, ground pork, ham and bacon; specified preparations |
| Other protein | 8 | Turkey, seafood, firm tofu and chickpeas |
| Fruit | 13 | Mango, pineapple, melon, pears, peaches, berries and cherries |
| Vegetable | 20 | Tomatoes, cucumbers, lettuce, peppers, cauliflower, mushrooms and asparagus |
| Grain or starch | 10 | Brown rice, quinoa, couscous, barley, sweet potato and breads |
| Dairy | 8 | Skim and reduced-fat milk, plain yogurt and cheeses |
| Nuts and fats | 6 | Avocado, almonds, walnuts, cashews and butter |

Use grams or kilograms for these additions. Only the original ten foods have verified household measures. A cup, slice or piece cannot be inferred for a new entry.

Meat requires the matching cut and preparation. For example, try `100 g roasted lean pork tenderloin`, `100 g cooked quinoa` or `100 g raw mango`. Broad descriptions such as `beef` or `pork` need clarification. Suggestions offer saved choices; they do not automatically select one.

The [full expansion report](../reports/food-groups-expansion.json) lists exact names, accepted aliases, source descriptions and IDs. All 124 records and the existing 30 portions passed the [pinned source check](../reports/catalog-source-check.json). Tests check every addition at 100 g, 250 g and 0.25 kg and reject unverified cups.

Catalog and calculation checks do not establish model extraction accuracy. The model can still miss foods, alter quantities or reject a supported phrase. The original frozen evaluation remains unchanged. [Selected live requests](../reports/food-groups-live-checks.json) retain actual model outputs separately.
