"""CLI entrypoint for petrophysical evaluation and lithofacies classification."""
from __future__ import annotations

import argparse
import json
from .petrophysics import evaluate_interval, generate_synthetic_well
from .classifier import GaussianFaciesClassifier, macro_f1


def main() -> None:
    parser = argparse.ArgumentParser(description="Well-Log Petrophysics & Lithofacies ML CLI")
    parser.add_argument("--intervals", type=int, default=350)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    data = generate_synthetic_well(n_intervals=args.intervals, seed=args.seed)
    split = int(len(data) * 0.75)
    clf = GaussianFaciesClassifier().fit(data[:split])
    test = data[split:]
    y_true = [lbl for _, lbl in test]
    y_pred = [clf.predict(s) for s, _ in test]
    petro = [evaluate_interval(s) for s, _ in test]
    pay_count = sum(1 for r in petro if r.is_net_pay)

    report = {
        "intervals_evaluated": len(test),
        "macro_f1": macro_f1(y_true, y_pred),
        "net_pay_intervals": pay_count,
        "net_pay_thickness_m": round(pay_count * 0.5, 2),
        "sample_pay_evaluation": petro[0].__dict__,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Well-Log-ML | Macro-F1={report['macro_f1']} | Net Pay={report['net_pay_thickness_m']} m ({pay_count} intervals)")


if __name__ == "__main__":
    main()
