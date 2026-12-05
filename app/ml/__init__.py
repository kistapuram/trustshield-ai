"""Machine-learning and analysis layer for TrustShield AI.

``GuardianService`` is the single entry point the web layer talks to. It owns
the trained models, runs the right engine for each channel, fuses the Fraud
Risk Score and produces the localised explanation.
"""
from __future__ import annotations

import threading
from functools import lru_cache
from pathlib import Path

from . import explainer, risk_engine
from .qr_engine import analyze_payload, decode_image
from .sms_engine import SMSEngine
from .upi_engine import UPIEngine

SMS_MODEL_FILE = "sms_model.joblib"
UPI_MODEL_FILE = "upi_hybrid_model.npz"


@lru_cache(maxsize=4)
def _load_engine(engine, path, mtime):
    """Share one copy of each model; ``mtime`` reloads it after retraining."""
    return engine.load(path)


def _engine(engine, path):
    return _load_engine(engine, path, path.stat().st_mtime if path.exists() else 0)


class GuardianService:
    """Thread-safe holder for the trained engines."""

    _lock = threading.Lock()

    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        self.sms = _engine(SMSEngine, self.model_dir / SMS_MODEL_FILE)
        self.upi = _engine(UPIEngine, self.model_dir / UPI_MODEL_FILE)

    # ------------------------------------------------------------------
    @property
    def status(self):
        return {
            "sms_model": self.sms.is_ready,
            "upi_model": self.upi.is_ready,
        }

    def reload(self):
        with self._lock:
            self.sms = _engine(SMSEngine, self.model_dir / SMS_MODEL_FILE)
            self.upi = _engine(UPIEngine, self.model_dir / UPI_MODEL_FILE)

    # ------------------------------------------------------------------
    # channel entry points
    # ------------------------------------------------------------------
    @staticmethod
    def _with_intel(signals, rule_score, extra):
        """Add blocklist / community signals to a rule score."""
        if not extra:
            return signals, rule_score
        return signals + extra, min(100, rule_score + sum(s["weight"] for s in extra))

    def check_sms(self, text, lang="en", intel=None):
        analysis = self.sms.analyze(text)
        analysis["signals"], analysis["rule_score"] = self._with_intel(
            analysis["signals"], analysis["rule_score"], intel(text) if intel else [])
        risk = risk_engine.fuse(analysis["ml_probability"], analysis["rule_score"], "sms")
        explanation = explainer.build_explanation(
            "sms", risk, analysis["signals"], lang,
            extra_context={
                "links": [
                    {"url": r["url"], "host": r["host"], "score": r["score"],
                     "is_official": r["is_official"]}
                    for r in analysis["links"]
                ],
                "top_terms": analysis["top_terms"],
            },
        )
        return {
            "channel": "sms",
            "input_preview": (text or "")[:300],
            "raw_input": text,
            **risk,
            "explanation": explanation,
            "signals": analysis["signals"],
            "details": {
                "ml_probability": analysis["ml_probability"],
                "rule_score": analysis["rule_score"],
                "links": analysis["links"],
                "top_terms": analysis["top_terms"],
                "length": analysis["length"],
            },
        }

    def check_qr(self, payload=None, image_bytes=None, lang="en", intel=None):
        decode_error = None
        payloads = []

        if image_bytes:
            payloads, decode_error = decode_image(image_bytes)
        if payload:
            payloads = list(payloads) + [payload]

        if not payloads:
            return {
                "channel": "qr",
                "error": decode_error or "Nothing to analyse. Upload a QR image or paste its text.",
                "risk_score": 0,
                "risk_band": "low",
            }

        # analyse every code found; report on the most dangerous one
        analyses = [analyze_payload(p) for p in payloads]
        if intel:
            for a in analyses:
                a["signals"], a["score"] = self._with_intel(
                    a["signals"], a["score"], intel(a["payload"]))
        analyses.sort(key=lambda a: a["score"], reverse=True)
        worst = analyses[0]

        # a QR that resolves to a UPI payment also gets the UPI model's opinion
        ml_prob = None
        upi_extra = None
        fields = worst.get("fields", {})
        if worst["kind"] == "upi" and self.upi.is_ready:
            amount = fields.get("amount")
            upi_extra = self.upi.analyze({
                "amount": float(amount) if amount else 0.0,
                "payee_vpa": fields.get("payee_vpa", ""),
                "payee_name": fields.get("payee_name", ""),
                "request_type": "pay",
                "first_time": True,
                "in_contacts": False,
                "note": fields.get("note", ""),
            })
            ml_prob = upi_extra["ml_probability"]

        risk = risk_engine.fuse(ml_prob, worst["score"], "qr")
        explanation = explainer.build_explanation(
            "qr", risk, worst["signals"], lang,
            extra_context={"fields": fields, "kind": worst["kind"],
                           "payload": worst["payload_preview"]},
        )

        return {
            "channel": "qr",
            "input_preview": worst["payload_preview"],
            "raw_input": worst["payload"],
            **risk,
            "explanation": explanation,
            "signals": worst["signals"],
            "details": {
                "kind": worst["kind"],
                "fields": fields,
                "codes_found": len(analyses),
                "all_payloads": [a["payload_preview"] for a in analyses],
                "rule_score": worst["score"],
                "ml_probability": ml_prob,
                "attention": (upi_extra or {}).get("attention", []),
                "decode_error": decode_error,
            },
        }

    def check_upi(self, ctx, lang="en", intel=None):
        analysis = self.upi.analyze(ctx)
        if intel:
            seen = " ".join(str(ctx.get(k) or "") for k in ("payee_vpa", "note"))
            analysis["signals"], analysis["rule_score"] = self._with_intel(
                analysis["signals"], analysis["rule_score"], intel(seen))
        risk = risk_engine.fuse(analysis["ml_probability"], analysis["rule_score"], "upi")

        vpa = ctx.get("payee_vpa", "")
        amount = ctx.get("amount") or 0
        preview = f"{vpa} - Rs.{float(amount):,.0f}" if vpa else f"Rs.{float(amount):,.0f}"

        explanation = explainer.build_explanation(
            "upi", risk, analysis["signals"], lang,
            extra_context={"attention": analysis["attention"], "request": ctx},
        )
        return {
            "channel": "upi",
            "input_preview": preview[:300],
            "raw_input": preview,
            **risk,
            "explanation": explanation,
            "signals": analysis["signals"],
            "details": {
                "ml_probability": analysis["ml_probability"],
                "rule_score": analysis["rule_score"],
                "attention": analysis["attention"],
                "features": analysis["features"],
                "request": {k: v for k, v in ctx.items() if k != "csrf_token"},
            },
        }


__all__ = [
    "GuardianService", "explainer", "risk_engine",
    "analyze_payload", "decode_image", "SMSEngine", "UPIEngine",
]
