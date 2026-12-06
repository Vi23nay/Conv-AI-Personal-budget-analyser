"""Reproducible NLU benchmark comparing rule, LLM, and hybrid modes on data/nlu_eval_set.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.preprocessor import InputPreprocessor
from nlu.extractor import NLUExtractor
from shared.config import get_config


def _item_signature(item: dict) -> tuple:
    return (
        item.get("category"),
        round(float(item["amount"]), 2) if item.get("amount") is not None else None,
        item.get("operation", "set"),
        bool(item.get("is_percentage", False)),
        bool(item.get("needs_clarification", False)),
    )


def evaluate_mode(mode: str, eval_path: Path) -> dict:
    """Evaluate a single NLU mode ('rule', 'llm', or 'hybrid') and return metrics."""
    cfg = get_config()
    mode_cfg = type(cfg)(**{**cfg.__dict__, "nlu_mode": mode})
    extractor = NLUExtractor(config=mode_cfg)
    preprocessor = InputPreprocessor()
    cases = json.loads(eval_path.read_text(encoding="utf-8"))

    total = len(cases)
    intent_correct = 0
    income_correct = 0
    exact_match = 0
    tp = fp = fn = 0
    latencies: list[float] = []
    failures: list[dict] = []

    for case in cases:
        prep = preprocessor.process("bench", case["text"])
        res = extractor.extract(
            prep.normalized_text,
            last_asked_category=case.get("last_asked_category"),
            last_referenced_category=case.get("last_referenced_category"),
        )
        latencies.append(res.latency_ms)

        ok_intent = res.intent == case["expected_intent"]
        ok_income = res.income_amount == case["expected_income"]
        if ok_intent:
            intent_correct += 1
        if ok_income:
            income_correct += 1

        exp_sigs = [_item_signature(i) for i in case.get("expected_items", [])]
        got_sigs = [_item_signature(i.to_dict()) for i in res.items]

        exp_pool = list(exp_sigs)
        case_tp = 0
        for g in got_sigs:
            if g in exp_pool:
                case_tp += 1
                exp_pool.remove(g)
        case_fp = len(got_sigs) - case_tp
        case_fn = len(exp_pool)
        tp += case_tp
        fp += case_fp
        fn += case_fn

        if ok_intent and ok_income and case_fp == 0 and case_fn == 0:
            exact_match += 1
        else:
            failures.append(
                {
                    "id": case["id"],
                    "text": case["text"],
                    "source": res.source,
                    "expected": {
                        "intent": case["expected_intent"],
                        "income": case["expected_income"],
                        "items": exp_sigs,
                    },
                    "got": {
                        "intent": res.intent,
                        "income": res.income_amount,
                        "items": got_sigs,
                    },
                }
            )

    precision = (tp / (tp + fp) * 100.0) if (tp + fp) else 100.0
    recall = (tp / (tp + fn) * 100.0) if (tp + fn) else 100.0
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (precision + recall)
        else 0.0
    )
    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, int(round(0.95 * (len(sorted_lat) - 1))))

    return {
        "mode": mode,
        "backend": (
            f"{extractor.active_backend}:{mode_cfg.ollama_model if extractor.active_backend == 'ollama' else mode_cfg.model_id}"
            if mode != "rule"
            else "deterministic"
        ),
        "cases": total,
        "intent_acc_pct": round(intent_correct / total * 100.0, 2),
        "income_acc_pct": round(income_correct / total * 100.0, 2),
        "slot_precision_pct": round(precision, 2),
        "slot_recall_pct": round(recall, 2),
        "slot_f1_pct": round(f1, 2),
        "exact_turn_match_pct": round(exact_match / total * 100.0, 2),
        "mean_latency_ms": round(sum(latencies) / total, 2),
        "p95_latency_ms": round(sorted_lat[p95_idx], 2),
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark NLU extraction modes")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["rule"],
        choices=["rule", "llm", "hybrid"],
        help="NLU modes to evaluate",
    )
    parser.add_argument(
        "--eval-path",
        default=str(ROOT_DIR / "data" / "nlu_eval_set.json"),
        help="Path to labeled evaluation JSON",
    )
    parser.add_argument(
        "--show-failures",
        action="store_true",
        help="Print per-case mismatches",
    )
    args = parser.parse_args()

    eval_path = Path(args.eval_path)
    results = [evaluate_mode(m, eval_path) for m in args.modes]

    print(
        "| Mode | Backend | Cases | Intent Acc | Income Acc | Slot F1 | Exact Turn | Mean Latency | P95 Latency |"
    )
    print(
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    for r in results:
        print(
            f"| {r['mode']} | {r['backend']} | {r['cases']} | "
            f"{r['intent_acc_pct']:.1f}% | {r['income_acc_pct']:.1f}% | "
            f"{r['slot_f1_pct']:.1f}% | {r['exact_turn_match_pct']:.1f}% | "
            f"{r['mean_latency_ms']:.1f} ms | {r['p95_latency_ms']:.1f} ms |"
        )

    if args.show_failures:
        for r in results:
            if r["failures"]:
                print(f"\n--- Mismatches for mode={r['mode']} ---")
                for f in r["failures"]:
                    print(json.dumps(f))


if __name__ == "__main__":
    main()
