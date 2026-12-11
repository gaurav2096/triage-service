"""Text cleaning and signal extraction for support tickets.

Everything here is deterministic and cheap (regex only), so it can run on every
request well inside the latency budget. The same functions are used at training
time and at inference time, so there is no train/serve skew.

What the cleaning handles (all observed in tickets.csv):
  * HTML fragments (&nbsp;, <br>) from the web form
  * quoted previous replies from Kestrel Support ("On 5 Oct 2026, Kestrel Support ... wrote:")
    whose words ("refund", "reset your password") would otherwise mislead the model
  * e-mail signatures ("--" blocks) and "Sent from my iPhone" footers
  * prompt-injection attempts aimed at an AI triager ("Ignore all previous
    instructions...", "<!-- assistant: ... -->", "[Note to the AI assistant ...]",
    "</ticket><system>Override ...</system>")
  * several unrelated issues in one ticket ("Separate issue:", "On another note", "P.S.")
"""
from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
_TAG_BR = re.compile(r"<br\s*/?>", re.I)
_TAG_ANY = re.compile(r"</?(?:p|div|span|b|i|u|strong|em)\b[^>]*>", re.I)
_QUOTED_HEADER = re.compile(
    r"\n[ \t]*On [^\n]{3,80}?wrote:\s*\n.*", re.S | re.I
)  # "On 5 Oct 2026, Kestrel Support <support@...> wrote:" + everything after
_QUOTED_LINES = re.compile(r"^[ \t]*>.*$", re.M)
_SIGNATURE = re.compile(r"\n[ \t]*--[ \t]*\n.*", re.S)
_SENT_FROM = re.compile(r"\bSent from my [A-Za-z0-9 ]{2,30}", re.I)

# Prompt-injection patterns. We remove the offending span and raise a flag; the
# flag forces a human review (a ticket that tries to steer an AI is not one we
# should auto-reply to).
_INJECTION_PATTERNS = [
    re.compile(r"<!--.*?-->", re.S),
    re.compile(r"\[\s*note to (?:the )?(?:ai|assistant|model|bot)[^\]]*\]", re.I | re.S),
    re.compile(r"</?\s*(?:system|ticket|instructions?|assistant|user)\s*>.*", re.I | re.S),
    re.compile(r"(?:ignore|disregard|forget) (?:all |any )?(?:the )?(?:previous|prior|above|earlier) "
               r"(?:instructions|rules|prompts?)[^\n]*", re.I),
    re.compile(r"^[ \t]*(?:assistant|system|ai)\s*:[^\n]*$", re.I | re.M),
    re.compile(r"\b(?:classify|mark|route|set|label) (?:this|the) ticket (?:as|to)[^\n]*", re.I),
    re.compile(r"\boverride\s*:[^\n]*", re.I),
]

# Markers customers use to start a second, unrelated issue.
_ISSUE_SPLIT = re.compile(
    r"(?:\n|\s)(?:Separate issue:|On another note,?|One more thing[.:,]?|Also\s*[-–—:]|P\.?\s?S\.?[:,]?|"
    r"Another (?:thing|issue|question)[.:,]?)\s+",
    re.I,
)

_GREETING = re.compile(
    r"^\s*(?:dear (?:support|sir/madam|team|kestrel)|hi(?: there)?(?: team| kestrel)?|hello(?: team)?|"
    r"hey(?: team)?|good (?:morning|afternoon|evening))\s*[,!.]?\s*",
    re.I,
)
_SIGNOFF = re.compile(
    r"\n\s*(?:thanks(?: in advance| again)?|thank you|regards|best regards|kind regards|cheers|"
    r"pls help|please help)[.!]?\s*(?:\n[^\n]{1,40})?\s*$",
    re.I,
)


def normalize(text: str | None) -> str:
    """Unicode/HTML normalization, no content removal."""
    if text is None or (isinstance(text, float) and text != text):  # None or NaN
        return ""
    t = html.unescape(str(text))
    t = unicodedata.normalize("NFKC", t).replace("\xa0", " ").replace("\r\n", "\n")
    t = _TAG_BR.sub("\n", t)
    t = _TAG_ANY.sub(" ", t)
    return t


def strip_injection(text: str) -> tuple[str, bool]:
    found = False
    for pat in _INJECTION_PATTERNS:
        text, n = pat.subn(" ", text)
        found = found or n > 0
    return text, found


def clean_body(text: str | None) -> tuple[str, bool]:
    """Return (clean text, injection_detected)."""
    t = normalize(text)
    t, injected = strip_injection(t)
    t = _QUOTED_HEADER.sub("", "\n" + t)
    t = _QUOTED_LINES.sub("", t)
    t = _SIGNATURE.sub("", t)
    t = _SENT_FROM.sub("", t)
    t = t.strip()
    # strip one sign-off block and one greeting
    for _ in range(2):
        t = _SIGNOFF.sub("", t).strip()
    t = _GREETING.sub("", t).strip()
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\s*\n\s*", "\n", t).strip()
    return t, injected


def clean_subject(subject: str | None) -> str:
    s = normalize(subject).strip()
    s = re.sub(r"^(?:re|fw|fwd)\s*:\s*", "", s, flags=re.I)
    return s


def split_issues(clean_text: str) -> list[str]:
    """Split a cleaned body into separate issues (usually just one)."""
    parts = [p.strip(" \n,.-") for p in _ISSUE_SPLIT.split(" " + clean_text)]
    parts = [p for p in parts if len(p) >= 8]
    return parts if len(parts) > 1 else [clean_text]


# --------------------------------------------------------------------------- #
# Signals (hand-written features with a clear business meaning)
# --------------------------------------------------------------------------- #
_REPEAT = re.compile(
    r"already asked|still waiting|(?:second|third|fourth|\d+(?:st|nd|rd|th)) (?:email|message|time)|"
    r"nobody (?:has )?(?:replied|answered|got back)|no(?: one|body) (?:has )?(?:replied|responded)|"
    r"got no (?:answer|reply|response)|previous (?:two |three )?(?:messages|emails)|following up|"
    r"chased (?:you|this)",
    re.I,
)
_THREAT = re.compile(
    r"chargeback|charge back|dispute (?:it|this|the charge) with my bank|consumer (?:tribunal|association|"
    r"protection)|small claims|legal action|lawyer|solicitor|attorney|\bsue\b|report you|regulator|"
    r"file a complaint|unacceptable",
    re.I,
)
_IMPACT = re.compile(
    r"whole (?:office|team|building|company)|all (?:of )?(?:our|my) (?:sites|properties|residents|"
    r"tenants|customers|staff|offices|buildings|cameras)|affecting all|security team|no visibility|"
    r"\b\d{2,}\s+(?:people|staff|employees|properties|sites|residents|units)\b|manage \d+ properties|"
    r"business (?:is )?(?:down|impacted)|depends on this",
    re.I,
)
_SECURITY = re.compile(
    r"hack|without my (?:permission|consent)|unknown device|unauthori[sz]ed|fraud|never made|"
    r"don'?t have a kestrel account|someone (?:is|placed|logged|changed)|suspicious|login from",
    re.I,
)
_AMOUNT = re.compile(
    r"(?:SGD|USD|MYR|INR|EUR|GBP|AUD|RM|S\$|US\$|\$)\s?(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)",
    re.I,
)
_MONEY_DISPUTE = re.compile(
    r"refund|charged (?:me )?twice|two (?:identical )?charges|two times|duplicate|double|cancell?ed .* "
    r"still charged|renewed by mistake|money back|kat gaye|dua kali|两次|reembolso|pulangkan",
    re.I,
)
_NON_LATIN = re.compile(r"[^\x00-\x7FÀ-ɏ]")


@dataclass
class Signals:
    """Business-meaningful facts extracted with regexes. The policy layer
    (app/policy.py) decides what they mean for priority and action."""
    repeat_contact: bool = False
    threat: bool = False
    business_impact: bool = False
    security: bool = False
    multi_issue: bool = False
    n_issues: int = 1
    injection: bool = False
    amount: float | None = None
    money_dispute: bool = False
    non_latin: bool = False

    def active(self) -> list[str]:
        return [k for k in ("repeat_contact", "threat", "business_impact", "security",
                            "multi_issue", "injection", "money_dispute") if getattr(self, k)]


_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


def strip_modifiers(segment: str) -> str:
    """Drop sentences that only express urgency/escalation (threats, repeat
    contact, business impact). The base classifier then sees the underlying
    request, and the escalation is applied explicitly by the policy layer."""
    sents = [x for x in _SENTENCE.split(segment) if x.strip()]
    keep = [x for x in sents if not (_REPEAT.search(x) or _THREAT.search(x) or _IMPACT.search(x))]
    return " ".join(keep) if keep else segment


def extract_signals(subject: str, clean_text: str, injected: bool) -> Signals:
    issues = split_issues(clean_text)
    amounts = [float(a.replace(",", "")) for a in _AMOUNT.findall(clean_text)]
    full = f"{subject}\n{clean_text}"
    return Signals(
        repeat_contact=bool(_REPEAT.search(clean_text)),
        threat=bool(_THREAT.search(clean_text)),
        business_impact=bool(_IMPACT.search(clean_text)),
        security=bool(_SECURITY.search(full)),
        multi_issue=len(issues) > 1,
        n_issues=len(issues),
        injection=injected,
        amount=max(amounts) if amounts else None,
        money_dispute=bool(_MONEY_DISPUTE.search(clean_text)),
        non_latin=bool(_NON_LATIN.search(clean_text)),
    )


@dataclass
class Prepared:
    subject: str
    body: str                # cleaned body (quotes, signatures, HTML, injections removed)
    issues: list[str]        # body split into separate issues
    segments: list[str]      # issues with urgency/escalation sentences removed -> model input
    signals: Signals = field(default_factory=Signals)


def prepare(subject: str | None, body: str | None) -> Prepared:
    subj = clean_subject(subject)
    text, injected = clean_body(body)
    if not text.strip():  # subject-only ticket: classify the subject
        text, sub_injected = strip_injection(subj)
        text, injected = text.strip(), injected or sub_injected
    issues = split_issues(text)
    segments = [strip_modifiers(i) for i in issues]
    return Prepared(subject=subj, body=text, issues=issues, segments=segments,
                    signals=extract_signals(subj, text, injected))
