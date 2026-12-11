"""Training: out-of-fold predictions -> calibration -> thresholds -> final fit.

Validation folds are grouped by normalized ticket text, so a customer's
re-sent ticket ("Re: ...", same body) never sits in both train and validation.
Without grouping, ~10% of tickets have a near-twin in the training folds and
every number looks better than it will be on new tickets.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from .model import LightModel
from .policy import PolicyConfig
from .preprocess import prepare

DEFAULT_ERROR_COST_RATIO = 10.0  # a wrong automatic decision costs ~10x a human review


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class PlattCalibrator:
    """confidence = sigmoid(a * logit(raw) + b). Two numbers, easy to audit."""

    def __init__(self, a: float = 1.0, b: float = 0.0):
        self.a, self.b = a, b

    def fit(self, raw: np.ndarray, correct: np.ndarray) -> "PlattCalibrator":
        lr = LogisticRegression(C=1e6).fit(_logit(raw).reshape(-1, 1), correct.astype(int))
        self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def predict(self, raw) -> np.ndarray:
        z = self.a * _logit(np.asarray(raw, dtype=float)) + self.b
        return 1.0 / (1.0 + np.exp(-z))


def group_key(clean_body: str) -> str:
    return re.sub(r"\d+", "#", clean_body.lower()).strip()


BUSINESS_TZ = "Asia/Singapore"


def created_before(df: pd.DataFrame, date: str) -> pd.Series:
    """Boolean mask: ticket created before `date` (YYYY-MM-DD, business time zone)."""
    ts = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
    return ts < pd.Timestamp(date, tz=BUSINESS_TZ)


def load_tickets(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"subject", "body"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return df


def out_of_fold(df: pd.DataFrame, preps, n_splits: int = 5, seed: int = 0, C: float = 3.0,
                policy: PolicyConfig | None = None) -> pd.DataFrame:
    groups = [group_key(p.body) for p in preps]
    rows: list[dict | None] = [None] * len(df)
    gkf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, va in gkf.split(df, groups=groups):
        m = LightModel(C=C, policy=policy).fit([preps[i] for i in tr], df.team.values[tr],
                                               df.priority.values[tr], df.action.values[tr])
        for i in va:
            p = m.predict(preps[i])
            rows[i] = dict(team=p.team, priority=p.priority, action=p.action,
                           raw=p.raw_confidence, p_auto=p.p_auto_reply)
    oof = pd.DataFrame(rows, index=df.index)
    for t in ("team", "priority", "action"):
        oof[f"true_{t}"] = df[t].values
        oof[f"ok_{t}"] = oof[t].values == df[t].values
    oof["ok_all"] = oof.ok_team & oof.ok_priority & oof.ok_action
    return oof


def choose_thresholds(oof: pd.DataFrame, error_cost_ratio: float = DEFAULT_ERROR_COST_RATIO) -> dict:
    """Where to draw the "not confident -> hand on" line.

    Chow's reject rule: hand a ticket on when the expected cost of acting on
    it, P(wrong) * c_error, exceeds the cost of a review, c_review. So
    escalate when P(correct) < 1 - c_review / c_error.

    Adjustment for label noise: `confidence` estimates P(prediction matches
    the label), and the labels themselves disagree with each other on a few %
    of tickets, so even the most confident predictions only match ~94% of the
    time (the "ceiling", measured on the confident half out-of-fold). Mismatches
    up to that ceiling are mostly label noise that a reviewer would not fix
    either, so the rule is applied to the error above the ceiling:
        escalate when confidence < ceiling - c_review / c_error
    """
    ceiling = float(oof.ok_all[oof.confidence >= oof.confidence.median()].mean())
    t_escalate = ceiling - 1.0 / error_cost_ratio
    low, high = oof[oof.confidence < t_escalate], oof[oof.confidence >= t_escalate]
    auto = high[high.action == "auto_reply"]
    return {
        "escalate_below": round(t_escalate, 4),
        "noise_ceiling": round(ceiling, 4),
        "error_cost_ratio": error_cost_ratio,
        "escalate_share_oof": round(len(low) / len(oof), 4),
        "acc_all_below": round(float(low.ok_all.mean()), 4) if len(low) else None,
        "acc_all_above": round(float(high.ok_all.mean()), 4),
        "auto_reply_precision_oof": round(float((auto.true_action == "auto_reply").mean()), 4),
        "auto_reply_share_oof": round(len(auto) / len(oof), 4),
    }


def train(df: pd.DataFrame, *, C: float = 3.0, error_cost_ratio: float = DEFAULT_ERROR_COST_RATIO,
          n_splits: int = 5, seed: int = 0, policy: PolicyConfig | None = None,
          verbose: bool = True) -> LightModel:
    preps = [prepare(s, b) for s, b in zip(df.subject, df.body)]

    oof = out_of_fold(df, preps, n_splits=n_splits, seed=seed, C=C, policy=policy)
    cal = PlattCalibrator().fit(oof.raw.values, oof.ok_all.values)
    oof["confidence"] = cal.predict(oof.raw.values)
    thresholds = choose_thresholds(oof, error_cost_ratio)

    model = LightModel(C=C, policy=policy).fit(preps, df.team.values, df.priority.values, df.action.values)
    model.calibrator = cal
    model.thresholds = {"escalate_below": thresholds["escalate_below"]}
    model.meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "n_train": int(len(df)),
        "train_ticket_ids": sorted(df["ticket_id"].tolist()) if "ticket_id" in df else [],
        "C": C,
        "oof_metrics": {
            "team_acc": round(float(oof.ok_team.mean()), 4),
            "priority_acc": round(float(oof.ok_priority.mean()), 4),
            "action_acc": round(float(oof.ok_action.mean()), 4),
            "all_three_acc": round(float(oof.ok_all.mean()), 4),
        },
        "threshold_choice": thresholds,
        "calibrator": {"a": cal.a, "b": cal.b},
    }
    model.meta["threshold_curve"] = _curve(oof)
    if verbose:
        print(summary(model))
    return model


def _curve(oof: pd.DataFrame) -> list[str]:
    rows = []
    for t in (0.0, 0.75, 0.80, 0.85, 0.90):
        low, kept = oof[oof.confidence < t], oof[oof.confidence >= t]
        auto = kept[kept.action == "auto_reply"]
        prec = (auto.true_action == "auto_reply").mean()
        acc_low = f"{low.ok_all.mean():.3f}" if len(low) else "  -  "
        rows.append(f"  {t:.2f}: handed on {len(low) / len(oof):5.1%}  acc(handed on)={acc_low}  "
                    f"acc(kept)={kept.ok_all.mean():.3f}  auto-reply precision={prec:.3f}")
    return rows


def summary(model: LightModel) -> str:
    m = model.meta
    return "\n".join([
        f"trained on {m['n_train']} tickets (sklearn {m['sklearn_version']})",
        f"out-of-fold (grouped 5-fold): {m['oof_metrics']}",
        f"threshold choice: {m['threshold_choice']}",
        "\nout-of-fold trade-off: threshold -> share handed on, accuracy (all three fields) of each side",
        *m.get("threshold_curve", []),
    ])
