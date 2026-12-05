"""Fraud Risk Score fusion.

The statistical model and the rule layer are two largely independent sources
of evidence, so they are combined with a damped noisy-OR rather than a plain
average::

    P(fraud) = 1 - (1 - a*p_model) * (1 - b*p_rules)

This has the properties the product needs:

* either source alone can raise the alarm (a confident model on an unseen
  phrasing, or an unmistakable rule hit the model has never been trained on);
* neither source alone saturates the score, so an explanation is always
  meaningful;
* agreement between the two sources is reported as confidence.

Risk bands: 0-30 low, 31-60 medium
(suspicious), 61-100 high.
"""
from __future__ import annotations

ML_WEIGHT = 0.92
RULE_WEIGHT = 0.88

BANDS = (
    ("low", 0, 30),
    ("medium", 31, 60),
    ("high", 61, 100),
)


def band_for(score):
    for name, lo, hi in BANDS:
        if lo <= score <= hi:
            return name
    return "high" if score > 100 else "low"


def fuse(ml_probability, rule_score, channel="sms"):
    """Return the fused 0-100 Fraud Risk Score and its supporting numbers."""
    rule_p = max(0.0, min(float(rule_score) / 100.0, 1.0))

    if ml_probability is None:
        # model unavailable: fall back to rules, but cap the ceiling so the
        # system never claims certainty it does not have
        score = rule_p * 92.0
        confidence = 0.55
        ml_p = None
    else:
        ml_p = max(0.0, min(float(ml_probability), 1.0))
        combined = 1.0 - (1.0 - ML_WEIGHT * ml_p) * (1.0 - RULE_WEIGHT * rule_p)
        score = combined * 100.0
        # confidence is high when both sources agree
        confidence = 1.0 - abs(ml_p - rule_p)
        confidence = 0.45 + 0.55 * max(0.0, min(confidence, 1.0))

    score = int(round(max(0.0, min(score, 100.0))))
    return {
        "risk_score": score,
        "risk_band": band_for(score),
        "confidence": round(float(confidence), 4),
        "ml_probability": round(ml_p, 4) if ml_p is not None else None,
        "rule_score": int(rule_score),
        "channel": channel,
        "model_available": ml_probability is not None,
    }


def rank_signals(signals, limit=6):
    """Order signals by contribution, dropping neutral/positive-safety ones
    from the top of the warning list."""
    scored = [s for s in signals if s.get("weight", 0) > 0]
    scored.sort(key=lambda s: s.get("weight", 0), reverse=True)
    return scored[:limit]
