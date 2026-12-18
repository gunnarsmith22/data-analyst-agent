"""Generates FICTIONAL store sales data (data/sample_sales.csv) for demos and tests."""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)

REGIONS = ["North", "South", "East", "West"]
CATEGORIES = {  # category: (base price, price spread)
    "Electronics": (220, 120),
    "Furniture": (310, 150),
    "Office Supplies": (18, 10),
    "Clothing": (45, 20),
}
GROWTH = {"Electronics": 0.25, "Furniture": -0.05, "Office Supplies": 0.08, "Clothing": 0.15}

rows = []
dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")
for order_id in range(1, 3001):
    date = dates[rng.integers(len(dates))]
    category = rng.choice(list(CATEGORIES))
    base, spread = CATEGORIES[category]
    years_in = (date - dates[0]).days / 365
    # Each category trends up or down over time so there is something to find.
    keep_probability = (1 + GROWTH[category] * years_in) / 1.6
    if rng.random() > keep_probability:
        continue
    quantity = int(rng.integers(1, 6))
    unit_price = round(max(2.0, rng.normal(base, spread / 3)), 2)
    discount = float(rng.choice([0, 0, 0, 0.1, 0.2]))
    rows.append({
        "order_id": order_id,
        "date": date.date().isoformat(),
        "region": rng.choice(REGIONS, p=[0.3, 0.2, 0.3, 0.2]),
        "category": category,
        "quantity": quantity,
        "unit_price": unit_price,
        "discount": discount,
        "revenue": round(quantity * unit_price * (1 - discount), 2),
        "customer_rating": None if rng.random() < 0.05 else int(rng.integers(1, 6)),
    })

out = Path(__file__).resolve().parent / "sample_sales.csv"
pd.DataFrame(rows).to_csv(out, index=False)
print(f"Wrote {len(rows)} orders to {out.name}")
