"""Reproduce the data findings quoted in the README.

    python scripts/analyze_data.py --data tickets.csv
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.policy import PRIORITIES  # noqa: E402
from app.preprocess import prepare  # noqa: E402
from app.training import load_tickets  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="tickets.csv")
    df = load_tickets(ap.parse_args().data)
    preps = [prepare(s, b) for s, b in zip(df.subject, df.body)]
    sig = pd.DataFrame([vars(p.signals) for p in preps])
    print(f"{len(df)} tickets, {df.created_at.min()[:10]} .. {df.created_at.max()[:10]}")
    for t in ("team", "priority", "action"):
        print(f"  {t}: {df[t].value_counts().to_dict()}")

    # label noise: identical bodies with different labels
    pairs = {t: [] for t in ("team", "priority", "action")}
    for _, g in df.groupby("body"):
        for i, j in itertools.combinations(range(len(g)), 2):
            for t in pairs:
                pairs[t].append(g[t].iloc[i] != g[t].iloc[j])
    print(f"\nlabel disagreement between identical texts ({len(pairs['team'])} pairs): "
          + ", ".join(f"{t} {np.mean(v):.1%}" for t, v in pairs.items()))

    # refund/charge disputes: where does P3 turn into P2?
    m = sig.money_dispute & sig.amount.notna() & ~(sig.threat | sig.business_impact | sig.repeat_contact
                                                    | sig.multi_issue)
    d = df[m].assign(amount=sig.amount[m])
    for p in ("P3", "P2"):
        a = d[d.priority == p].amount
        print(f"disputes labeled {p}: n={len(a)}, amount range {a.min():.2f} .. {a.max():.2f}")

    print("\nescalation signals vs labels:")
    for k in ("threat", "business_impact", "repeat_contact", "multi_issue", "security", "injection"):
        s = sig[k].astype(bool)
        print(f"  {k:16s} n={s.sum():4d}  priority {df.priority[s].value_counts().sort_index().to_dict()}  "
              f"human {(df.action[s] == 'human').mean():.0%}")

    non_latin = sig.non_latin.astype(bool)
    print(f"\nnon-Latin script tickets: {non_latin.mean():.1%};  empty subject: {(df.subject == '').mean():.1%}")
    print(f"auto_reply labels that are P4: {(df.priority[df.action == 'auto_reply'] == 'P4').mean():.1%}")
    ts = pd.to_datetime(df.created_at, utc=True).dt.tz_convert("Asia/Singapore")
    print("P1/P2 share by weekday:", (df.priority.isin(["P1", "P2"]).groupby(ts.dt.dayofweek).mean().round(2)
                                    .to_dict()))
    _ = PRIORITIES


if __name__ == "__main__":
    main()
