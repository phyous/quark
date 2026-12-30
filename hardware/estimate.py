"""Compare material budgets and estimated mass. Uses only the standard library."""

import csv
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(filename):
    with (HERE / filename).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate ID in {filename}")
    return rows


def estimate(version, purchases, parts):
    costs = {r["id"]: int(r["quantity"]) * Decimal(r[f"{version}_unit_usd"]) for r in purchases}
    mass = sum(Decimal(r[f"{version}_total_g"]) for r in parts)
    return costs, mass


def main():
    purchases = read("bom.csv")
    parts = read("inventory.csv")
    count = sum(int(r["count_in_model"] or 0) for r in parts)
    printed = sum(int(r["count_in_model"]) for r in parts if r["category"] == "printed")
    print(f"{count} modeled pieces, including {printed} printed pieces.")
    previous = None
    for version in ("v23", "v33"):
        costs, mass = estimate(version, purchases, parts)
        print(f"{version.upper()}   ${sum(costs.values()):,.2f} parts   {mass:,.1f} g estimated")
        if previous is not None:
            for name, cost in costs.items():
                delta = cost - previous[name]
                if delta:
                    print(f"  {name:<16} {delta:+.2f} USD")
        previous = costs


if __name__ == "__main__":
    main()
