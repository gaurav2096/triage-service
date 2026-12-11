"""Held-out report for the README: baselines, threshold table, novel vs repeated texts.

    python train.py --train-before 2026-11-01 --out artifacts/model_sep_oct.joblib
    python evaluate.py --data tickets.csv --mode local --model artifacts/model_sep_oct.joblib \\
        --from-date 2026-11-01 --out artifacts/nov_preds.csv
    python scripts/holdout_report.py
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import model_store  # noqa: E402
from app.preprocess import prepare  # noqa: E402
from app.training import created_before, load_tickets  # noqa: E402

FLAGS = ("repeat_contact", "threat", "business_impact", "security", "multi_issue", "injection",
         "money_dispute", "non_latin")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="tickets.csv")
    ap.add_argument("--split", default="2026-11-01")
    ap.add_argument("--preds", default="artifacts/nov_preds.csv")
    ap.add_argument("--model", default="artifacts/model_sep_oct.joblib")
    args = ap.parse_args()

    df = load_tickets(args.data)
    tr_mask = created_before(df, args.split).values
    tr, te = df[tr_mask], df[~tr_mask]
    preps = [prepare(s, b) for s, b in zip(df.subject, df.body)]
    body = [p.body for p in preps]
    flags = np.array([[float(getattr(p.signals, f)) for f in FLAGS] + [float(p.signals.amount is not None
                      and p.signals.amount >= 200)] for p in preps])

    print(f"train {len(tr)} / test {len(te)}\n\nBaselines on the test month")
    for t in ("team", "priority", "action"):
        m = tr[t].mode()[0]
        print(f"  majority {t:8s}: acc {accuracy_score(te[t], [m] * len(te)):.3f}  "
              f"macro-F1 {f1_score(te[t], [m] * len(te), average='macro'):.3f}")
    # single-stage baseline: one TF-IDF + LR per field on the cleaned body + signal flags
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=60000)
    btr = [b for b, m in zip(body, tr_mask) if m]
    bte = [b for b, m in zip(body, tr_mask) if not m]
    Xtr = sp.hstack([w.fit_transform(btr), c.fit_transform(btr), sp.csr_matrix(2 * flags[tr_mask])]).tocsr()
    Xte = sp.hstack([w.transform(bte), c.transform(bte), sp.csr_matrix(2 * flags[~tr_mask])]).tocsr()
    for t in ("team", "priority", "action"):
        p = LogisticRegression(C=3, max_iter=5000).fit(Xtr, tr[t]).predict(Xte)
        print(f"  single-stage {t:8s}: acc {accuracy_score(te[t], p):.3f}  macro-F1 {f1_score(te[t], p, average='macro'):.3f}")

    if not os.path.exists(args.preds):
        sys.exit(f"\n{args.preds} not found - run the evaluate.py command in this script's docstring first")
    d = pd.read_csv(args.preds, dtype={"subject": str}, keep_default_na=False)
    d["conf"] = d.pred_confidence.astype(float)
    d["ok"] = (d.team == d.pred_team) & (d.priority == d.pred_priority) & (d.action == d.pred_action)
    print(f"\nService on the test month: all three fields correct {d.ok.mean():.1%}, mean confidence {d.conf.mean():.3f}")
    # threshold table from the light model's own predictions (before any deferral)
    model = model_store.load(args.model)
    lp = [model.predict(p) for p, m in zip(preps, tr_mask) if not m]
    conf = np.array([x.confidence for x in lp])
    ok = np.array([(x.team, x.priority, x.action) == (a, b, c)
                   for x, a, b, c in zip(lp, te.team, te.priority, te.action)])
    auto_true = (te.action == "auto_reply").values
    print(f"light model alone: all three correct {ok.mean():.1%}")
    print("\nline  handed-on  light model right on handed-on  kept right  auto-replyable handed on")
    for line in (0.80, 0.84, 0.88, 0.90, 0.95):
        low = conf < line
        acc_low = f"{ok[low].mean():.1%}" if low.any() else "-"
        print(f"{line:.2f}  {low.mean():8.1%}  {acc_low:>30s}  {ok[~low].mean():9.1%}  {(auto_true & low).sum():8d}")
    deferred = d.pred_reason.str.startswith("Low confidence")
    print(f"\ndeferred {deferred.sum()} tickets, {d.ok[deferred].mean():.0%} fully correct; "
          f"upper bound with a perfect LLM on them: {(d.ok | deferred).mean():.1%} (from {d.ok.mean():.1%})")

    norm = lambda s: re.sub(r"\d+", "#", s.lower())  # noqa: E731
    seen = {norm(b) for b in btr}
    d["seen"] = [norm(b) in seen for b in bte]
    for k, g in d.groupby("seen"):
        print(f"{'repeated' if k else 'novel':8s} texts n={len(g):3d}: team {(g.team == g.pred_team).mean():.1%}  "
              f"priority {(g.priority == g.pred_priority).mean():.1%}")


if __name__ == "__main__":
    main()
