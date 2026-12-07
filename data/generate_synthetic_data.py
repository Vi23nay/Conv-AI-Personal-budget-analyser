"""Seeded synthetic data generator for reproducible budget experiments (seed=42).

Run directly to regenerate `data/synthetic_profiles.json` or inspect synthetic
utterance benchmarks without using any real financial data or PII.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent


def generate_profiles(seed: int = 42) -> dict:
    """Create deterministic synthetic budget profiles using a fixed RNG seed."""
    rng = random.Random(seed)

    def jitter(base: int, spread: int = 500) -> float:
        return float(round((base + rng.randint(-spread, spread)) / 100) * 100)

    return {
        "metadata": {
            "description": (
                f"Fully synthetic persona budgets generated with seed={seed} "
                "for Phase I testing and demonstration. Zero PII."
            ),
            "currency": "INR",
            "seed": seed,
        },
        "profiles": {
            "entry_engineer": {
                "label": "Early-Career Software Engineer",
                "income": 65000.0,
                "expenses": {
                    "housing": 18000.0,
                    "utilities": jitter(3200, 200),
                    "groceries": jitter(6500, 300),
                    "transport": jitter(3000, 200),
                    "dining_entertainment": jitter(5500, 400),
                },
            },
            "grad_student": {
                "label": "Graduate Student (Synthetic)",
                "income": 25000.0,
                "expenses": {
                    "housing": 9000.0,
                    "utilities": 1500.0,
                    "groceries": 4500.0,
                    "transport": 1800.0,
                    "education": 2000.0,
                },
            },
            "overspending_household": {
                "label": "High-Spend Household (Deficit Test)",
                "income": 80000.0,
                "expenses": {
                    "housing": 34000.0,
                    "utilities": 6500.0,
                    "groceries": 14000.0,
                    "transport": 8500.0,
                    "dining_entertainment": 16500.0,
                    "healthcare": 4500.0,
                },
            },
            "freelancer_partial": {
                "label": "Freelancer (Missing Categories Test)",
                "income": 50000.0,
                "expenses": {
                    "housing": 16000.0,
                    "groceries": 5000.0,
                },
            },
        },
    }


if __name__ == "__main__":
    output_path = DATA_DIR / "synthetic_profiles.json"
    payload = generate_profiles(seed=42)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Generated synthetic profiles at {output_path}")
