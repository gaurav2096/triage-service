"""Light model: TF-IDF (word + character n-grams) + logistic regression.

Two-stage design
----------------
1. Base classifier (per issue segment, urgency sentences stripped):
   team, base priority and base action of the underlying request.
2. Policy layer (app/policy.py): escalation rules + human-review rules.

Multi-issue tickets: every issue is classified separately; the most urgent one
decides team and priority (ties: the first issue), which is how the labels in
tickets.csv were assigned.

Confidence
----------
raw = P(team) * P(priority of every segment) * P(action)   (action = 1 when the
policy forces human). `raw` is mapped with isotonic regression, fitted on
out-of-fold predictions, to an estimate of P(team, priority and action all
correct). That calibrated number is the `confidence` returned by the API and is
what the routing thresholds are set on.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from .policy import PRIORITIES, PolicyConfig, decide_action, escalate_priority, triggered
from .preprocess import Prepared, Signals

_DIGITS = re.compile(r"\d")
_STOP = ENGLISH_STOP_WORDS | {"ks", "kestrel", "pls", "hi", "thanks", "order"}


def model_text(segment: str) -> str:
    # Order numbers, amounts and dates carry no class information on their own.
    return _DIGITS.sub("0", segment.lower())


@dataclass
class LightPrediction:
    team: str
    priority: str
    action: str
    base_priority: str
    model_action: str
    p_team: float
    p_priority: float
    p_action: float
    p_auto_reply: float
    raw_confidence: float
    confidence: float
    human_reasons: list[str]
    key_terms: list[str]
    team_probs: dict[str, float] = field(default_factory=dict)
    priority_probs: dict[str, float] = field(default_factory=dict)
    signals: Signals = field(default_factory=Signals)


class LightModel:
    def __init__(self, C: float = 3.0, policy: PolicyConfig | None = None):
        self.C = C
        self.policy = policy or PolicyConfig()
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                    sublinear_tf=True, max_features=60000)
        self.team_clf: LogisticRegression | None = None
        self.pri_clf: LogisticRegression | None = None
        self.act_clf: LogisticRegression | None = None
        self.calibrator: IsotonicRegression | None = None
        self.thresholds: dict[str, float] = {}
        self.meta: dict = {}

    # ------------------------------------------------------------------ fit
    def _X(self, texts: list[str]):
        texts = [model_text(t) for t in texts]
        return sp.hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()

    def fit(self, preps: list[Prepared], teams, priorities, actions) -> "LightModel":
        teams, priorities, actions = map(np.asarray, (teams, priorities, actions))
        single = np.array([not p.signals.multi_issue for p in preps])
        # Tickets whose priority/action label was changed by an escalation rule
        # can't teach the *base* priority/action, so they are left out of those
        # two classifiers (they still train the team classifier).
        unmodified = np.array([
            not any(v for k, v in triggered(p.signals, self.policy).items()
                    if k in ("repeat_contact", "threat", "business_impact", "over_limit", "multi_issue"))
            for p in preps
        ])
        seg = [p.segments[0] for p in preps]
        fit_texts = [model_text(s) for s, m in zip(seg, single) if m]
        self.word.fit(fit_texts)
        self.char.fit(fit_texts)

        X = self._X(seg)
        mk = lambda: LogisticRegression(C=self.C, max_iter=5000)
        self.team_clf = mk().fit(X[single], teams[single])
        self.pri_clf = mk().fit(X[unmodified], priorities[unmodified])
        self.act_clf = mk().fit(X[unmodified], actions[unmodified])
        return self

    # -------------------------------------------------------------- predict
    def predict(self, prep: Prepared) -> LightPrediction:
        segs = prep.segments or [prep.body]
        X = self._X(segs)
        pt = self.team_clf.predict_proba(X)
        pp = self.pri_clf.predict_proba(X)
        pa = self.act_clf.predict_proba(X)
        pri_classes = list(self.pri_clf.classes_)
        base = [pri_classes[k] for k in pp.argmax(1)]
        # most urgent issue wins; ties -> first issue
        j = min(range(len(segs)), key=lambda k: (PRIORITIES.index(base[k]), k))

        team = self.team_clf.classes_[pt[j].argmax()]
        p_team = float(pt[j].max())
        p_pri = float(np.prod(pp.max(1)))
        act_classes = list(self.act_clf.classes_)
        model_action = act_classes[pa[j].argmax()]
        p_auto = float(pa[j][act_classes.index("auto_reply")])

        sig = prep.signals
        priority = escalate_priority(base[j], sig, self.policy)
        action, reasons = decide_action(model_action, priority, sig, self.policy)
        p_act = 1.0 if reasons else float(pa[j].max())

        raw = p_team * p_pri * p_act
        conf = float(self.calibrator.predict([raw])[0]) if self.calibrator is not None else raw

        return LightPrediction(
            team=str(team), priority=priority, action=action, base_priority=base[j],
            model_action=model_action, p_team=p_team, p_priority=p_pri, p_action=p_act,
            p_auto_reply=p_auto, raw_confidence=raw, confidence=conf, human_reasons=reasons,
            key_terms=self._key_terms(X[j], team),
            team_probs={str(c): float(v) for c, v in zip(self.team_clf.classes_, pt[j])},
            priority_probs={str(c): float(v) for c, v in zip(pri_classes, pp[j])},
            signals=sig,
        )

    def _key_terms(self, x_row, team: str, k: int = 3) -> list[str]:
        """Word features that pushed hardest towards the predicted team."""
        n_word = len(self.word.vocabulary_)
        row = x_row[:, :n_word].tocoo()
        if row.nnz == 0:
            return []
        cls = list(self.team_clf.classes_).index(team)
        contrib = row.data * self.team_clf.coef_[cls, row.col]
        names = getattr(self, "_names", None)
        if names is None:
            names = self._names = self.word.get_feature_names_out()
        order = np.argsort(-contrib)
        terms = []
        for i in order:
            if contrib[i] <= 0 or len(terms) == k:
                break
            term = names[row.col[i]]
            words = term.split()
            if any(ch.isdigit() for ch in term) or any(w in _STOP for w in words) or len(term) < 3:
                continue
            if not any(term in t or t in term for t in terms):
                terms.append(term)
        return terms
