import json
from decimal import Decimal

import pytest

from calorie_counter.domain import Catalog, Mention, calculate


@pytest.mark.parametrize(
    ("food", "grams", "expected"),
    [
        ("raw 90% lean ground beef", "500", "880.0"),
        ("raw chicken breast", "500", "600.0"),
        ("raw 80% lean ground beef", "500", "1270.0"),
        ("pan-browned 90% lean ground beef crumbles", "150", "345.0"),
        ("pan-browned 80% lean ground beef crumbles", "150", "408.0"),
        ("dry enriched pasta", "75", "278.3"),
        ("cooked enriched pasta without added salt", "150", "237.0"),
        ("raw whole egg", "50", "71.5"),
        ("raw egg white", "50", "26.0"),
        ("scrambled whole egg", "100", "149.0"),
        ("olive oil", "10", "88.4"),
        ("raw strawberries", "150", "48.0"),
        ("boiled black beans without salt", "150", "198.0"),
        ("dry-heat cooked farmed Atlantic salmon", "150", "309.0"),
    ],
)
def test_checked_new_foods_have_independent_expected_calories(food, grams, expected):
    result = calculate((Mention(food, Decimal(grams), "g"),), Catalog.bundled())
    assert result.status == "complete"
    assert result.total_kcal == expected
    assert result.items[0]["source_description"]


@pytest.mark.parametrize(
    "food",
    [
        "ground beef",
        "beef",
        "chicken",
        "chicken breast",
        "cooked chicken breast",
        "pasta",
        "cooked ground beef",
    ],
)
def test_grams_do_not_resolve_ambiguous_food_identity(food):
    result = calculate((Mention(food, Decimal(500), "g"),), Catalog.bundled())
    assert result.status == "incomplete"
    assert result.total_kcal is None
    assert result.items[0]["fdc_id"] is None
    assert "ambiguous" in result.items[0]["uncounted_reason"]


@pytest.mark.parametrize("quantity,unit", [(None, None), (Decimal(1), "cup")])
def test_new_grams_only_food_needs_explicit_supported_amount(quantity, unit):
    result = calculate((Mention("olive oil", quantity, unit),), Catalog.bundled())
    assert result.status == "incomplete"
    assert result.items[0]["fdc_id"] == "171413"
    assert result.items[0]["grams"] is None
    assert result.items[0]["uncounted_reason"]


def test_partial_subtotal_excludes_ambiguous_food():
    result = calculate(
        (Mention("olive oil", Decimal(10), "g"), Mention("ground beef", Decimal(500), "g")),
        Catalog.bundled(),
    )
    assert result.status == "incomplete"
    assert result.total_kcal is None
    assert result.known_subtotal_kcal == "88.4"
    assert result.items[0]["uncounted_reason"] is None
    assert result.items[1]["kcal"] is None


@pytest.mark.parametrize(
    "food", ["cooked pasta", "cooked spaghetti", "boiled pasta", "boiled spaghetti"]
)
def test_ordinary_cooked_pasta_uses_disclosed_generic_average(food):
    result = calculate((Mention(food, Decimal(150), "g"),), Catalog.bundled())
    assert result.total_kcal == "237.0"
    assert result.items[0]["fdc_id"] == "169737"
    assert result.items[0]["source_description"] == ("Pasta, cooked, enriched, without added salt")


@pytest.mark.parametrize(
    "food",
    [
        "pasta",
        "dry pasta",
        "raw pasta",
        "cooked whole-wheat spaghetti",
        "cooked protein-fortified pasta",
        "cooked pasta with sauce",
        "cooked salted pasta",
    ],
)
def test_unlisted_pasta_modifiers_do_not_inherit_generic_cooked_record(food):
    result = calculate((Mention(food, Decimal(150), "g"),), Catalog.bundled())
    assert result.status == "incomplete"
    assert result.total_kcal is None
    assert result.items[0]["fdc_id"] is None


def test_listed_whole_wheat_pasta_has_its_own_record():
    result = calculate((Mention("cooked whole-wheat pasta", Decimal(150), "g"),), Catalog.bundled())
    assert result.total_kcal == "223.5"
    assert result.items[0]["fdc_id"] == "168910"


def test_every_alias_resolves_to_its_own_preparation():
    catalog = Catalog.bundled()
    assert len(catalog.foods) == 124
    for food in catalog.foods:
        assert catalog.resolve(food.name) is food
    assert catalog.resolve("raw 90% lean ground beef").fdc_id == "174030"
    assert catalog.resolve("raw 80% lean ground beef").fdc_id == "174036"
    assert catalog.resolve("dry enriched pasta").fdc_id == "169736"
    assert catalog.resolve("cooked enriched pasta without added salt").fdc_id == "169737"


def test_source_checker_rejects_unpinned_archive(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    archive = tmp_path / "wrong.zip"
    archive.write_bytes(b"not the pinned archive")
    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).parents[1] / "scripts/verify_catalog_source.py"),
            "--archive",
            str(archive),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["status"] == "fail"
    assert "SHA-256" in report["errors"][0]
    assert str(tmp_path) not in result.stdout


@pytest.mark.parametrize(
    ("food", "fdc_id", "expected"),
    [
        ("fried chicken breast", "171078", "187.0"),
        ("braised chicken breast", "171140", "157.0"),
        ("stewed chicken breast", "171478", "151.0"),
        ("rotisserie chicken breast", "171518", "137.0"),
        ("grilled chicken breast", "171534", "151.0"),
    ],
)
def test_chicken_preparations_have_distinct_checked_source_records(food, fdc_id, expected):
    result = calculate((Mention(food, Decimal(100), "g"),), Catalog.bundled())
    assert result.status == "complete"
    assert result.total_kcal == expected
    assert result.items[0]["fdc_id"] == fdc_id
    assert "meat only" in result.items[0]["source_description"]


@pytest.mark.parametrize(
    "food",
    [
        "cooked chicken breast",
        "boiled chicken breast",
        "breaded fried chicken breast",
        "grilled chicken breast with skin",
        "grilled chicken breast with sauce",
        "rotisserie barbecue chicken breast",
    ],
)
def test_unlisted_chicken_details_do_not_inherit_another_preparation(food):
    result = calculate((Mention(food, Decimal(100), "g"),), Catalog.bundled())
    assert result.status == "incomplete"
    assert result.items[0]["fdc_id"] is None
    assert result.total_kcal is None


def test_chicken_source_records_require_grams_instead_of_assumed_portions():
    result = calculate((Mention("grilled chicken breast", Decimal(1), "cup"),), Catalog.bundled())
    assert result.status == "incomplete"
    assert result.items[0]["fdc_id"] == "171534"
    assert result.items[0]["kcal"] is None


# Inspected USDA nutrient 1008 values, frozen independently of catalog/report lookup.
# Columns are exact food identity, FDC ID, kcal at 100 g and kcal at 250 g.
FOOD_GROUP_EXPECTATIONS = (
    ("raw boneless beef top sirloin cap steak lean only", "172173", "134.0", "335.0"),
    ("grilled boneless beef top sirloin cap steak lean only", "172170", "181.0", "452.5"),
    ("raw boneless beef ribeye lip-on lean only", "170839", "156.0", "390.0"),
    ("grilled boneless beef ribeye lip-on lean only", "171209", "207.0", "517.5"),
    ("raw boneless beef tenderloin steak lean only", "171767", "139.0", "347.5"),
    ("grilled boneless beef tenderloin steak lean only", "170641", "198.0", "495.0"),
    ("raw pork tenderloin lean only", "168249", "109.0", "272.5"),
    ("roasted pork tenderloin lean only", "168250", "143.0", "357.5"),
    ("raw boneless pork center loin chop lean only", "168263", "123.0", "307.5"),
    ("pan-broiled boneless pork center loin chop lean only", "168285", "162.0", "405.0"),
    ("raw 84% lean ground pork", "168372", "218.0", "545.0"),
    ("cooked 84% lean ground pork crumbles", "169192", "289.0", "722.5"),
    ("roasted boneless extra lean ham approximately 5% fat", "167871", "145.0", "362.5"),
    ("pan-fried pre-sliced pork bacon", "168322", "468.0", "1170.0"),
    ("raw whole-bird turkey breast meat only", "171098", "114.0", "285.0"),
    ("roasted whole-bird turkey breast meat only", "171496", "147.0", "367.5"),
    ("raw shrimp", "175179", "85.0", "212.5"),
    ("cooked shrimp", "175180", "99.0", "247.5"),
    ("raw Atlantic cod", "171955", "82.0", "205.0"),
    ("dry-heat cooked Atlantic cod", "171956", "105.0", "262.5"),
    ("raw firm tofu prepared with calcium sulfate", "172475", "144.0", "360.0"),
    ("boiled chickpeas without salt", "173757", "164.0", "410.0"),
    ("raw pear", "169118", "57.0", "142.5"),
    ("raw yellow peach", "169928", "39.0", "97.5"),
    ("raw mango", "169910", "60.0", "150.0"),
    ("raw pineapple", "169124", "50.0", "125.0"),
    ("raw watermelon", "167765", "30.0", "75.0"),
    ("raw cantaloupe", "169092", "34.0", "85.0"),
    ("raw green kiwifruit", "168153", "61.0", "152.5"),
    ("raw raspberries", "167755", "52.0", "130.0"),
    ("raw blackberries", "173946", "43.0", "107.5"),
    ("raw sweet cherries", "171719", "63.0", "157.5"),
    ("raw grapefruit", "173033", "32.0", "80.0"),
    ("raw honeydew melon", "169911", "36.0", "90.0"),
    ("raw plum", "169949", "46.0", "115.0"),
    ("raw ripe red tomato", "170457", "18.0", "45.0"),
    ("raw cucumber with peel", "168409", "15.0", "37.5"),
    ("raw romaine lettuce", "169247", "17.0", "42.5"),
    ("raw iceberg lettuce", "169248", "14.0", "35.0"),
    ("raw red sweet pepper", "170108", "26.0", "65.0"),
    ("raw green sweet pepper", "170427", "20.0", "50.0"),
    ("raw onion", "170000", "40.0", "100.0"),
    ("raw cabbage", "169975", "25.0", "62.5"),
    ("raw cauliflower", "169986", "25.0", "62.5"),
    ("boiled drained cauliflower without salt", "170397", "23.0", "57.5"),
    ("raw zucchini with skin", "169291", "17.0", "42.5"),
    ("boiled drained zucchini with skin without salt", "169292", "15.0", "37.5"),
    ("raw white mushrooms", "169251", "22.0", "55.0"),
    ("boiled drained white mushrooms without salt", "169252", "28.0", "70.0"),
    ("raw asparagus", "168389", "20.0", "50.0"),
    ("boiled drained asparagus", "168390", "22.0", "55.0"),
    ("boiled drained green peas without salt", "170420", "84.0", "210.0"),
    ("boiled drained yellow sweet corn without salt", "169999", "96.0", "240.0"),
    ("boiled drained green beans without salt", "169141", "35.0", "87.5"),
    ("raw peeled cucumber", "169225", "10.0", "25.0"),
    ("cooked long-grain brown rice", "169704", "123.0", "307.5"),
    ("cooked quinoa", "168917", "120.0", "300.0"),
    ("cooked couscous", "169700", "112.0", "280.0"),
    ("cooked bulgur", "170287", "83.0", "207.5"),
    ("cooked pearled barley", "170285", "123.0", "307.5"),
    ("baked sweet potato flesh without salt", "168483", "90.0", "225.0"),
    ("boiled peeled sweet potato without salt", "168484", "76.0", "190.0"),
    ("commercial white bread untoasted", "174924", "266.0", "665.0"),
    ("ready-to-bake or fry corn tortilla", "175036", "218.0", "545.0"),
    ("plain enriched bagel with calcium propionate untoasted", "174899", "264.0", "660.0"),
    ("skim milk with vitamins A and D", "171269", "34.0", "85.0"),
    ("1% milk with vitamins A and D", "170872", "42.0", "105.0"),
    ("2% milk with vitamins A and D", "171267", "50.0", "125.0"),
    ("plain skim-milk yogurt", "170887", "56.0", "140.0"),
    ("plain nonfat Greek yogurt", "170894", "59.0", "147.5"),
    ("cheddar cheese", "173414", "403.0", "1007.5"),
    ("whole-milk mozzarella cheese", "170845", "299.0", "747.5"),
    ("2% milkfat cottage cheese", "172182", "81.0", "202.5"),
    ("raw avocado", "171705", "160.0", "400.0"),
    ("unroasted almonds", "170567", "579.0", "1447.5"),
    ("English walnuts", "170187", "654.0", "1635.0"),
    ("raw cashews", "170162", "553.0", "1382.5"),
    ("salted butter", "173410", "717.0", "1792.5"),
    ("unsalted butter", "173430", "717.0", "1792.5"),
)


@pytest.mark.parametrize(("food", "fdc_id", "at_100g", "at_250g"), FOOD_GROUP_EXPECTATIONS)
@pytest.mark.parametrize(
    ("quantity", "unit", "expected_column"), [("100", "g", 0), ("250", "g", 1), ("0.25", "kg", 1)]
)
def test_food_groups_have_independent_100g_and_scaled_energy(
    food, fdc_id, at_100g, at_250g, quantity, unit, expected_column
):
    result = calculate((Mention(food, Decimal(quantity), unit),), Catalog.bundled())
    assert result.status == "complete"
    assert result.total_kcal == (at_100g, at_250g)[expected_column]
    assert result.items[0]["fdc_id"] == fdc_id
    assert result.items[0]["source_description"]


def test_food_group_additions_preserve_all_45_original_records_and_original_ten():
    import hashlib
    from pathlib import Path

    data = json.loads(Path("src/calorie_counter/resources/catalog.json").read_text())
    original = json.dumps(data["foods"][:45], sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(original.encode()).hexdigest() == (
        "718d39f7bc443c110442b9b4d5679709c2f7081097cf77e1ba98dee15cb6d58f"
    )
    frozen_ten = json.loads(Path("data/evaluation-catalog-v1.json").read_text())
    assert data["foods"][:10] == frozen_ten["foods"]
    added = data["foods"][45:]
    assert len(added) == 79
    assert {row["fdc_id"] for row in added} == {row[1] for row in FOOD_GROUP_EXPECTATIONS}
    assert all(row["portions"] == [] for row in added)
    for row in added:
        for alias in row["aliases"]:
            assert Catalog.bundled().resolve(alias).fdc_id == row["fdc_id"]


@pytest.mark.parametrize("food,fdc_id,at_100g,at_250g", FOOD_GROUP_EXPECTATIONS)
def test_every_food_group_addition_rejects_unverified_cups(food, fdc_id, at_100g, at_250g):
    result = calculate((Mention(food, Decimal(1), "cup"),), Catalog.bundled())
    assert result.status == "incomplete"
    assert result.total_kcal is None
    assert result.items[0]["fdc_id"] == fdc_id
    assert result.items[0]["grams"] is None


@pytest.mark.parametrize(
    "food",
    [
        "pork",
        "steak",
        "beef steak",
        "sirloin",
        "ribeye",
        "beef tenderloin",
        "cooked beef",
        "raw pork",
        "pork chop",
        "pork tenderloin",
        "ground pork",
        "cooked ground pork",
        "84% lean ground pork",
        "ham",
        "bacon",
        "shrimp",
        "cod",
        "tofu",
        "firm tofu",
        "turkey breast",
        "milk",
        "yogurt",
        "Greek yogurt",
        "brown rice",
        "quinoa",
        "sweet potato",
        "butter",
        "lettuce",
        "pepper",
        "raw lean beef ribeye",
        "fried pork tenderloin lean only",
        "grilled lean beef tenderloin steak with sauce",
        "breaded cooked shrimp",
        "cooked quinoa with butter",
        "sweetened plain nonfat Greek yogurt",
        "canned mango",
        "dried pear",
        "roasted cashews",
        "salted raw cashews",
        "grilled pork center loin chop lean only",
        "2% chocolate milk",
    ],
)
def test_unlisted_food_group_details_never_inherit_another_identity(food):
    result = calculate((Mention(food, Decimal(100), "g"),), Catalog.bundled())
    assert result.status == "incomplete"
    assert result.items[0]["fdc_id"] is None
    assert result.total_kcal is None


@pytest.mark.parametrize(
    "alias,fdc_id",
    [
        ("pear", "169118"),
        ("mango", "169910"),
        ("kiwi", "168153"),
        ("raspberries", "167755"),
        ("avocado", "171705"),
    ],
)
def test_simple_fruit_aliases_disclose_their_raw_source_basis(alias, fdc_id):
    result = calculate((Mention(alias, Decimal(100), "g"),), Catalog.bundled())
    assert result.items[0]["fdc_id"] == fdc_id
    assert "raw" in result.items[0]["source_description"]
