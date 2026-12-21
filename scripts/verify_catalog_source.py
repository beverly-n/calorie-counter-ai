"""Check the bundled catalog against an explicitly supplied, pinned USDA archive."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import BadZipFile, ZipFile

ARCHIVE_SHA256 = "b80817294b8850530aaedf2e515c02593b1824f763a0ff356e5c2081643e6fd0"
ARCHIVE_PREFIX = "FoodData_Central_sr_legacy_food_csv_2018-04/"
DEFAULT_CATALOG = Path(__file__).resolve().parents[1] / "src/calorie_counter/resources/catalog.json"


def verify(archive: Path, catalog_path: Path) -> dict:
    report = {
        "status": "fail",
        "scope": "USDA source provenance, not model accuracy",
        "expected_archive_sha256": ARCHIVE_SHA256,
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "catalog_sha256": hashlib.sha256(catalog_path.read_bytes()).hexdigest(),
        "errors": [],
        "foods": [],
    }
    errors = report["errors"]
    if report["archive_sha256"] != ARCHIVE_SHA256:
        errors.append("Archive SHA-256 does not match the pinned USDA archive.")
        return report
    catalog = json.loads(catalog_path.read_text())
    if catalog["archive_sha256"] != ARCHIVE_SHA256 or catalog["basis_grams"] != "100":
        errors.append("Catalog archive pin or 100 g energy basis does not match.")
    with ZipFile(archive) as source:

        def rows(name):
            with source.open(ARCHIVE_PREFIX + name) as stream:
                yield from csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"))

        ids = {food["fdc_id"] for food in catalog["foods"]}
        foods = {row["fdc_id"]: row for row in rows("food.csv") if row["fdc_id"] in ids}
        energies = {
            row["id"]: row
            for row in rows("food_nutrient.csv")
            if row["fdc_id"] in ids and row["nutrient_id"] == "1008"
        }
        portions = {row["id"]: row for row in rows("food_portion.csv") if row["fdc_id"] in ids}
        units = {row["id"]: row["name"] for row in rows("measure_unit.csv")}
        nutrient = next(row for row in rows("nutrient.csv") if row["id"] == "1008")
        if nutrient["unit_name"] != "KCAL" or nutrient["name"] != "Energy":
            errors.append("Nutrient 1008 is not the expected Energy KCAL record.")
        report["energy_nutrient"] = nutrient
        seen_ids = set()
        seen_aliases = {}
        for food in catalog["foods"]:
            food_id = food["fdc_id"]
            label = f"FDC {food_id}"
            if food_id in seen_ids:
                errors.append(f"{label}: duplicate food record.")
            seen_ids.add(food_id)
            for alias in set(food["aliases"] + [food["name"]]):
                key = " ".join(alias.casefold().split())
                if key in seen_aliases and seen_aliases[key] != food_id:
                    errors.append(f"{label}: alias collides with FDC {seen_aliases[key]}: {alias}.")
                seen_aliases[key] = food_id
            original = foods.get(food_id)
            if original is None or original["description"] != food["description"]:
                errors.append(f"{label}: exact food description does not match food.csv.")
            energy = energies.get(food["energy_record_id"])
            if (
                energy is None
                or energy["fdc_id"] != food_id
                or energy["amount"] != food["kcal_per_100g"]
            ):
                errors.append(f"{label}: energy record ID, food ID or KCAL value does not match.")
            checked_portions = []
            for portion in food["portions"]:
                original_portion = portions.get(portion["source_portion_id"])
                fields = {
                    "fdc_id": food_id,
                    "modifier": portion["source_modifier"],
                    "amount": portion["source_amount"],
                    "gram_weight": portion["source_grams"],
                }
                if original_portion is None or any(
                    original_portion[key] != value for key, value in fields.items()
                ):
                    errors.append(
                        f"{label}: source portion {portion['source_portion_id']} differs."
                    )
                elif original_portion["measure_unit_id"] not in units:
                    errors.append(f"{label}: source portion measure unit is absent.")
                else:
                    checked_portions.append(
                        original_portion
                        | {"measure_unit_name": units[original_portion["measure_unit_id"]]}
                    )
            report["foods"].append(
                {
                    "fdc_id": food_id,
                    "description": food["description"],
                    "energy_record_id": food["energy_record_id"],
                    "kcal_per_100g": food["kcal_per_100g"],
                    "source_portions": checked_portions,
                }
            )
    report["food_count"] = len(report["foods"])
    report["source_portion_count"] = sum(len(food["source_portions"]) for food in report["foods"])
    report["status"] = "fail" if errors else "pass"
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    args = parser.parse_args()
    try:
        report = verify(args.archive, args.catalog)
    except (OSError, ValueError, KeyError, TypeError, StopIteration, BadZipFile) as exc:
        report = {
            "status": "fail",
            "errors": [f"Cannot verify source inputs ({type(exc).__name__})."],
        }
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
