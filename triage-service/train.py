"""Train the light model and save it.

    python train.py                                   # all of tickets.csv -> artifacts/model.joblib
    python train.py --train-before 2026-11-01 \\
        --out artifacts/model_sep_oct.joblib          # time-based holdout model (see README)
"""
from __future__ import annotations

import argparse
import time

from app import model_store
from app.training import DEFAULT_ERROR_COST_RATIO, created_before, load_tickets, summary, train


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="tickets.csv")
    ap.add_argument("--out", default="artifacts/model.joblib")
    ap.add_argument("--train-before", help="only use tickets created before this date (YYYY-MM-DD)")
    ap.add_argument("--error-cost-ratio", type=float, default=DEFAULT_ERROR_COST_RATIO,
                    help="cost of a wrong automatic decision / cost of a human review (sets the threshold)")
    ap.add_argument("--C", type=float, default=3.0, help="inverse regularization strength")
    args = ap.parse_args()

    df = load_tickets(args.data)
    if args.train_before:
        df = df[created_before(df, args.train_before)].reset_index(drop=True)
        print(f"using {len(df)} tickets created before {args.train_before}")

    t0 = time.time()
    model = train(df, C=args.C, error_cost_ratio=args.error_cost_ratio, verbose=False)
    model_store.save(model, args.out)  # save first, then report
    print(f"saved {args.out} in {time.time() - t0:.1f}s\n{summary(model)}")


if __name__ == "__main__":
    main()
