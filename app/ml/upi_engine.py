"""UPI transaction fraud engine.

Turns the handful of things a user can realistically tell us about a pending
payment into the 20-dimensional feature vector consumed by the Hybrid
Contrastive + Attention network, then pairs the network's probability with
explicit rule signals so the warning can be explained in plain language.
"""
from __future__ import annotations

import math
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from .datasets import UPI_FEATURES
from .hybrid_model import HybridContrastiveAttentionNet
from .qr_engine import vpa_risk

# Human-readable labels for the attention explanation.
FEATURE_LABELS = {
    "amount_log": "transaction amount",
    "amount_deviation": "how unusual this amount is for you",
    "hour_sin": "time of day",
    "hour_cos": "time of day",
    "is_night": "late-night timing",
    "new_payee": "first-time payee",
    "payee_age_days": "how long this payee has been known",
    "txn_count_24h": "number of transfers in the last 24 hours",
    "failed_attempts_24h": "recent failed attempts",
    "is_collect_request": "incoming collect (pull) request",
    "handle_risk": "payment handle reputation",
    "vpa_entropy": "how random the UPI ID looks",
    "name_mismatch": "name does not match the UPI ID",
    "in_contacts": "payee saved in your contacts",
    "device_change": "new device or SIM",
    "location_change": "unusual location",
    "note_urgency": "pressure wording in the payment note",
    "round_amount": "suspiciously round amount",
    "velocity_spike": "burst of recent transfers",
    "beneficiary_reports": "reports against this beneficiary",
}

URGENCY_WORDS = [
    "urgent", "urgently", "immediately", "emergency", "fast", "quick", "now",
    "asap", "penalty", "fine", "block", "blocked", "expire", "expiry",
    "last chance", "refund", "verify", "kyc", "unblock", "prize", "reward",
    "cashback", "lottery", "winner", "help", "hospital", "stuck",
    "turant", "jaldi", "तुरंत", "जल्दी", "వెంటనే",
]


def _entropy(s):
    if not s:
        return 0.0
    counts = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(s)
    h = -sum((c / n) * math.log2(c / n) for c in counts.values())
    return h / 4.5          # normalise roughly to 0..1


def build_features(ctx):
    """Map a request context dict onto the ``UPI_FEATURES`` vector.

    Expected (all optional) keys: ``amount``, ``payee_vpa``, ``payee_name``,
    ``request_type`` ('pay'|'collect'), ``in_contacts``, ``first_time``,
    ``payee_age_days``, ``note``, ``new_device``, ``unusual_location``,
    ``txn_count_24h``, ``failed_attempts_24h``, ``usual_amount``,
    ``beneficiary_reports``, ``hour``.
    """
    amount = float(ctx.get("amount") or 0)
    usual = float(ctx.get("usual_amount") or 900.0)
    hour = ctx.get("hour")
    if hour is None:
        hour = datetime.now().hour
    hour = int(hour) % 24

    vpa = (ctx.get("payee_vpa") or "").strip()
    v_score, v_signals, parts = vpa_risk(vpa)
    local = parts.get("local", "")

    first_time = bool(ctx.get("first_time", True))
    payee_age = float(ctx.get("payee_age_days") or (0 if first_time else 180))
    in_contacts = bool(ctx.get("in_contacts", False))
    collect = str(ctx.get("request_type", "pay")).lower() == "collect"

    note = (ctx.get("note") or "").lower()
    urgency = sum(1 for w in URGENCY_WORDS if w in note)
    note_urgency = min(urgency / 3.0, 1.0)

    name = (ctx.get("payee_name") or "").strip().lower()
    name_core = re.sub(r"[^a-z]", "", name)
    vpa_core = re.sub(r"[^a-z]", "", local.lower())
    mismatch = bool(name_core and vpa_core and len(name_core) > 3
                    and name_core[:4] not in vpa_core)

    txn_24h = float(ctx.get("txn_count_24h") or 0)
    failed_24h = float(ctx.get("failed_attempts_24h") or 0)
    reports = float(ctx.get("beneficiary_reports") or 0)

    vec = [
        math.log1p(amount) / 12.0,
        float(np.clip((math.log1p(amount) - math.log1p(usual)) / 1.6, -3, 6)),
        math.sin(2 * math.pi * hour / 24),
        math.cos(2 * math.pi * hour / 24),
        float(hour >= 23 or hour <= 5),
        float(first_time),
        float(np.clip(math.log1p(payee_age) / 7.0, 0, 1)),
        float(np.clip(txn_24h / 15.0, 0, 1)),
        float(np.clip(failed_24h / 6.0, 0, 1)),
        float(collect),
        float(np.clip(v_score / 100.0, 0, 1)),
        float(np.clip(_entropy(local), 0, 1)),
        float(mismatch),
        float(in_contacts),
        float(bool(ctx.get("new_device", False))),
        float(bool(ctx.get("unusual_location", False))),
        float(note_urgency),
        float(amount >= 5000 and amount % 1000 == 0),
        float(np.clip(txn_24h / 12.0, 0, 1)),
        float(np.clip(reports / 5.0, 0, 1)),
    ]
    return np.asarray(vec, dtype=np.float64), v_signals


def rule_signals(ctx, v_signals):
    """Explicit UPI fraud rules that complement the neural model."""
    signals = []
    score = 0

    def add(code, weight, text):
        nonlocal score
        score += weight
        signals.append({"code": code, "weight": weight, "text": text})

    amount = float(ctx.get("amount") or 0)
    collect = str(ctx.get("request_type", "pay")).lower() == "collect"
    first_time = bool(ctx.get("first_time", True))
    in_contacts = bool(ctx.get("in_contacts", False))
    note = (ctx.get("note") or "").lower()

    for sig in v_signals:
        add(sig["code"], sig["weight"], sig["text"])

    if collect:
        if first_time or not in_contacts:
            add("collect_from_unknown", 32,
                "Someone you do not know is *requesting* money from you. Approving it "
                "takes money out of your account - it never brings money in.")
        else:
            add("collect_request", 18,
                "This is a request for money, not an incoming payment. Approving it will debit you.")

    if ctx.get("initiated_by") == "them":
        add("unsolicited", 20,
            "You did not start this payment - the other person contacted you first.")

    if first_time and amount >= 5000:
        add("new_payee_high_value", 22,
            f"This is a first-time transfer of Rs.{amount:,.0f} to a payee you have never paid before.")
    elif first_time:
        add("new_payee", 10, "You have never paid this UPI ID before.")

    if not in_contacts and amount >= 10000:
        add("unknown_high_value", 16,
            "A large amount is going to someone who is not in your contacts.")

    hits = [w for w in URGENCY_WORDS if w in note]
    if hits:
        add("note_pressure", min(10 + 5 * len(hits), 24),
            "The payment note pressures you to act quickly ('{}').".format("', '".join(hits[:3])))

    if ctx.get("new_device"):
        add("new_device", 14, "This payment is being made from a new device or SIM.")
    if ctx.get("unusual_location"):
        add("new_location", 12, "The payment location is different from your usual pattern.")

    hour = ctx.get("hour")
    hour = datetime.now().hour if hour is None else int(hour) % 24
    if (hour >= 23 or hour <= 5) and amount >= 2000:
        add("night_transfer", 12,
            "A significant transfer at an unusual hour is a common fraud pattern.")

    reports = float(ctx.get("beneficiary_reports") or 0)
    if reports > 0:
        add("reported_beneficiary", min(20 + int(reports) * 8, 45),
            f"This UPI ID has been reported {int(reports)} time(s) by other users.")

    failed = float(ctx.get("failed_attempts_24h") or 0)
    if failed >= 3:
        add("failed_attempts", 14,
            "There have been several failed payment attempts recently.")

    return signals, int(np.clip(score, 0, 100))


class UPIEngine:
    """Serves the trained Hybrid Contrastive + Attention network."""

    def __init__(self, model=None):
        self.model = model

    @classmethod
    def load(cls, path):
        path = Path(path)
        if not path.exists():
            return cls(None)
        try:
            return cls(HybridContrastiveAttentionNet.load(path))
        except Exception:
            return cls(None)

    @property
    def is_ready(self):
        return self.model is not None

    def analyze(self, ctx):
        x, v_signals = build_features(ctx)
        signals, rule_score = rule_signals(ctx, v_signals)

        ml_prob = None
        attention = []
        if self.is_ready:
            ml_prob = float(self.model.predict_proba(x[None, :])[0])
            raw = self.model.explain(x[None, :], top_k=5)
            for item in raw:
                attention.append({
                    "feature": item["feature"],
                    "label": FEATURE_LABELS.get(item["feature"], item["feature"]),
                    "weight": round(item["weight"], 4),
                    "value": round(item["value"], 4),
                })

        return {
            "ml_probability": ml_prob,
            "rule_score": rule_score,
            "signals": signals,
            "attention": attention,
            "features": {name: round(float(v), 4)
                         for name, v in zip(UPI_FEATURES, x)},
        }
