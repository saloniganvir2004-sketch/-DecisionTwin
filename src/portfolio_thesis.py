"""Local-first portfolio thesis tracking.

Thesis statuses are based on user-recorded observations, not automatic
financial advice or independently verified market signals.
"""

import json
from datetime import date
from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/portfolio_theses.json")

STATUSES = ["Intact", "Needs Review", "Invalidated"]


def load_theses():
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        return []
    try:
        data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_theses(theses):
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = DATA_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(theses, indent=2), encoding="utf-8")
    temporary.replace(DATA_PATH)


def add_thesis(
    company,
    ticker,
    entry_price,
    position_size,
    thesis,
    assumptions,
    evidence_to_monitor,
    invalidation_conditions,
    review_date,
):
    theses = load_theses()
    theses.append({
        "id": f"TH-{date.today():%Y%m%d}-{len(theses) + 1:03d}",
        "created_date": date.today().isoformat(),
        "company": company.strip(),
        "ticker": ticker.strip().upper(),
        "entry_price": float(entry_price),
        "position_size": float(position_size),
        "investment_thesis": thesis.strip(),
        "key_assumptions": assumptions.strip(),
        "evidence_to_monitor": evidence_to_monitor.strip(),
        "invalidation_conditions": invalidation_conditions.strip(),
        "review_date": str(review_date),
        "status": "Intact",
        "latest_observation": "",
        "observation_date": "",
        "price_note": "",
        "review_notes": "",
    })
    save_theses(theses)
    return theses[-1]


def update_thesis(thesis_id, **updates):
    theses = load_theses()
    allowed = {
        "status", "latest_observation", "observation_date",
        "price_note", "review_notes", "review_date",
    }
    for thesis in theses:
        if thesis.get("id") == thesis_id:
            thesis.update({
                key: value for key, value in updates.items()
                if key in allowed
            })
            save_theses(theses)
            return thesis
    raise KeyError(f"Thesis not found: {thesis_id}")


def thesis_summary(theses):
    columns = [
        "id", "company", "ticker", "created_date", "review_date",
        "status", "entry_price", "position_size", "investment_thesis",
        "latest_observation", "observation_date", "price_note",
    ]
    return pd.DataFrame([{c: t.get(c, "") for c in columns} for t in theses])
