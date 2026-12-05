"""SMS phishing detection engine.

Combines two complementary views of a message:

1. **Statistical** - TF-IDF over word and character n-grams feeding a soft
   voting ensemble of Logistic Regression and Random Forest (the candidate
   baseline text classifiers).
2. **Symbolic** - explicit fraud-pattern rules covering the families listed
  : fake payment notifications, phishing links, fake rewards,
   urgent payment requests, requests for sensitive information and
   misleading content.

The symbolic layer is what lets the system explain *why* a message is
suspicious rather than only labelling it, and it keeps the engine useful for
Hindi/Telugu messages that the English-trained classifier has not seen.
"""
from __future__ import annotations

import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .url_analyzer import analyze_text_links

# ---------------------------------------------------------------------------
# rule vocabulary (English + common Hindi/Telugu transliterations & script)
# ---------------------------------------------------------------------------
RULES = {
    "urgency": {
        "weight": 14,
        "terms": [
            "immediately", "urgent", "urgently", "within 24 hours", "within 24hrs",
            "right now", "act now", "hurry", "last chance", "expires today",
            "expire today", "expiring", "today itself", "before 6 pm", "in 30 minutes",
            "limited time", "quickly", "at once", "asap", "final notice",
            "turant", "abhi", "jaldi", "तुरंत", "अभी", "जल्दी", "వెంటనే", "ఇప్పుడే",
        ],
    },
    "threat": {
        "weight": 18,
        "terms": [
            "will be blocked", "will be suspended", "will be deactivated",
            "will be frozen", "will be closed", "will be disconnected",
            "account blocked", "account suspended", "card blocked", "is blocked",
            "services will stop", "legal action", "penalty", "fine will be",
            "band ho jayega", "बंद हो जाएगा", "ब्लॉक", "నిలిపివేయబడుతుంది", "బ్లాక్",
        ],
    },
    "credential_request": {
        "weight": 30,
        "terms": [
            "share the otp", "share otp", "send otp", "tell otp", "otp share",
            "your upi pin", "enter your upi pin", "enter upi pin", "share your pin",
            "atm pin", "debit card number", "credit card number", "card number",
            "cvv", "expiry date", "net banking password", "netbanking password",
            "login password", "user id and password", "aadhaar number",
            "pan number", "account number and ifsc", "send your bank details",
            "share your bank details", "mpin", "otp batao", "pin batao",
            "ओटीपी", "पिन बताइए", "ఓటీపీ", "పిన్",
        ],
    },
    "reward_lure": {
        "weight": 20,
        "terms": [
            "you have won", "you won", "congratulations", "congrats", "lucky draw",
            "lottery", "kbc", "prize", "jackpot", "claim your", "free recharge",
            "cashback of", "reward points", "gift voucher", "bumper offer",
            "selected winner", "you are selected", "lucky winner",
            "inaam", "इनाम", "लॉटरी", "बधाई", "బహుమతి", "లాటరీ", "అభినందనలు",
        ],
    },
    "refund_lure": {
        "weight": 22,
        "terms": [
            "refund", "refund initiated", "refund is pending", "refund approved",
            "accept the refund", "accept the request", "accept request",
            "income tax refund", "subsidy", "amount will be credited",
            "to receive the amount", "to get your money back",
            "वापसी", "रिफंड", "రీఫండ్",
        ],
    },
    "kyc_scam": {
        "weight": 24,
        "terms": [
            "kyc", "kyc expired", "kyc update", "update your kyc", "complete kyc",
            "re-kyc", "pan card is not linked", "aadhaar is not updated",
            "link your pan", "verify your account", "account verification",
            "reactivate your account", "केवाईसी", "కెవైసి",
        ],
    },
    "payment_panic": {
        "weight": 16,
        "terms": [
            "has been debited", "was debited", "debited from your account",
            "if not done by you", "if this was not you", "not you?",
            "unauthorised transaction", "unauthorized transaction",
            "suspicious activity", "to cancel this transaction",
            "to reverse this transaction", "to stop this payment",
        ],
    },
    "collect_request": {
        "weight": 26,
        "terms": [
            "accept the upi request", "accept the request i sent",
            "approve the request", "approve payment request",
            "collect request", "enter your pin to receive",
            "enter pin to receive", "enter your upi pin to receive",
            "pin to receive money", "accept to receive money",
        ],
    },
    "impersonation": {
        "weight": 22,
        "terms": [
            "bank manager", "bank official", "customer care executive",
            "security team", "from the bank", "this is from",
            "army officer", "posted in", "indian army", "defence personnel",
            "sent money by mistake", "sent by mistake", "wrong transfer",
            "return the money", "help me urgently", "hospital emergency",
        ],
    },
    "investment_scam": {
        "weight": 20,
        "terms": [
            "double your money", "guaranteed returns", "guaranteed profit",
            "work from home", "earn daily", "earn per day", "part time job",
            "joining fee", "registration fee", "invest now", "trading account",
            "crypto", "forex", "no documents", "instant loan", "loan approved",
        ],
    },
    "contact_bait": {
        "weight": 12,
        "terms": [
            "whatsapp on", "whatsapp me", "call immediately", "call now on",
            "contact on", "message on whatsapp", "telegram",
        ],
    },
}

SAFE_MARKERS = [
    "do not share this otp", "never share this otp", "do not share it with anyone",
    "never asks for otp", "never ask for otp", "do not share this code",
    "reply stop to opt out", "reply stop to unsubscribe", "t&c apply",
    "avl bal", "available balance", "upi ref", "helpline",
]

PHONE_RE = re.compile(r"(?:\+?91[\-\s]?)?[6-9]\d{9}\b")
AMOUNT_RE = re.compile(r"(?:rs\.?|inr|₹)\s?[\d,]+(?:\.\d{1,2})?", re.I)
UPI_ID_RE = re.compile(r"\b[\w.\-]{2,}@(?:ok\w+|ybl|paytm|upi|axl|ibl|apl|sbi|hdfcbank|icici|axisbank|barodampay|\w{2,})\b", re.I)


# ---------------------------------------------------------------------------
# rule scoring
# ---------------------------------------------------------------------------
def rule_signals(text):
    """Return ``(signals, rule_score)`` for a message."""
    low = " " + re.sub(r"\s+", " ", (text or "").lower()) + " "
    signals = []
    score = 0

    for name, spec in RULES.items():
        hits = [t for t in spec["terms"] if t in low]
        if hits:
            weight = spec["weight"]
            # several independent hits in one family add a little, not a lot
            weight += min(len(hits) - 1, 3) * 3
            score += weight
            signals.append({
                "code": name,
                "weight": weight,
                "hits": hits[:4],
            })

    # links inside the message
    link_reports, worst_link = analyze_text_links(text)
    if link_reports:
        score += min(worst_link, 40)
        signals.append({
            "code": "suspicious_link" if worst_link >= 25 else "contains_link",
            "weight": min(worst_link, 40),
            "hits": [r["host"] for r in link_reports if r["host"]][:3],
        })

    # surface-level tells
    letters = [c for c in (text or "") if c.isalpha()]
    if len(letters) >= 25:
        caps_ratio = sum(c.isupper() for c in letters) / len(letters)
        if caps_ratio > 0.6:
            score += 8
            signals.append({"code": "shouting_caps", "weight": 8, "hits": []})

    phones = PHONE_RE.findall(text or "")
    if phones and not link_reports:
        score += 10
        signals.append({"code": "callback_number", "weight": 10, "hits": phones[:2]})

    if AMOUNT_RE.search(text or "") and any(
        s["code"] in ("urgency", "threat", "refund_lure", "reward_lure") for s in signals
    ):
        score += 6
        signals.append({"code": "money_with_pressure", "weight": 6, "hits": []})

    upi_ids = UPI_ID_RE.findall(text or "")
    if upi_ids:
        signals.append({"code": "contains_upi_id", "weight": 4, "hits": upi_ids[:2]})
        score += 4

    # genuine-traffic markers pull the score back down
    safe_hits = [m for m in SAFE_MARKERS if m in low]
    if safe_hits:
        relief = min(10 + 4 * len(safe_hits), 22)
        score -= relief
        signals.append({"code": "safe_marker", "weight": -relief, "hits": safe_hits[:3]})

    return signals, int(np.clip(score, 0, 100)), link_reports


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
def build_pipeline():
    """TF-IDF (word + char) -> soft-voting LR + Random Forest."""
    features = FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), min_df=2, max_features=40000,
            sublinear_tf=True, strip_accents=None, lowercase=True)),
        ("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=60000,
            sublinear_tf=True, lowercase=True)),
    ])
    clf = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(C=6.0, max_iter=2000, class_weight="balanced")),
            ("rf", RandomForestClassifier(
                n_estimators=300, max_depth=None, min_samples_leaf=2,
                class_weight="balanced_subsample", n_jobs=-1, random_state=42)),
        ],
        voting="soft",
        weights=[1.2, 1.0],
    )
    return Pipeline([("features", features), ("clf", clf)])


class SMSEngine:
    """Loads the trained pipeline and produces explainable verdicts."""

    def __init__(self, pipeline=None):
        self.pipeline = pipeline

    # -- persistence ----------------------------------------------------
    @classmethod
    def load(cls, path):
        path = Path(path)
        if not path.exists():
            return cls(None)
        pipeline = joblib.load(path)
        # one message at a time: parallel tree prediction only costs memory
        forest = getattr(pipeline.named_steps["clf"], "named_estimators_", {}).get("rf")
        if forest is not None:
            forest.n_jobs = 1
        return cls(pipeline)

    def save(self, path):
        joblib.dump(self.pipeline, Path(path))

    @property
    def is_ready(self):
        return self.pipeline is not None

    # -- inference -------------------------------------------------------
    def model_probability(self, text):
        if not self.is_ready:
            return None
        return float(self.pipeline.predict_proba([text])[0][1])

    def top_terms(self, text, k=6):
        """Words the Logistic Regression weighted most heavily for this message."""
        if not self.is_ready:
            return []
        try:
            feats = self.pipeline.named_steps["features"]
            lr = self.pipeline.named_steps["clf"].named_estimators_["lr"]
            vec = feats.transform([text])
            coefs = lr.coef_[0]
            names = feats.get_feature_names_out()
            row = vec.tocoo()
            contrib = [(names[j], float(v * coefs[j])) for j, v in zip(row.col, row.data)]
            contrib = [c for c in contrib if c[1] > 0 and not c[0].startswith("char__")]
            contrib.sort(key=lambda t: t[1], reverse=True)
            out, seen = [], set()
            for name, val in contrib:
                term = name.split("__", 1)[-1].strip()
                if len(term) < 3 or term in seen:
                    continue
                seen.add(term)
                out.append({"term": term, "weight": round(val, 4)})
                if len(out) >= k:
                    break
            return out
        except Exception:
            return []

    def analyze(self, text):
        """Full analysis of one message."""
        text = (text or "").strip()
        signals, rule_score, link_reports = rule_signals(text)
        ml_prob = self.model_probability(text)

        return {
            "text": text,
            "ml_probability": ml_prob,
            "rule_score": rule_score,
            "signals": signals,
            "links": link_reports,
            "top_terms": self.top_terms(text),
            "length": len(text),
        }
