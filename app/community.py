"""Community threat intelligence.

Curated blocklist entries and user reports are matched against every check, so
a UPI ID, link or phone number that others have flagged raises the score.

A single report never changes anyone's score: community reports count only
after an administrator approves one, or ``REPORT_THRESHOLD`` different
accounts have reported the same indicator.
"""
from __future__ import annotations

import re

from sqlalchemy import func

from .extensions import db
from .ml.url_analyzer import OFFICIAL_DOMAINS, analyze_url, extract_urls
from .models import BlocklistEntry, ScamReport

REPORT_THRESHOLD = 3
KINDS = {"vpa": "UPI ID", "domain": "Website / link", "phone": "Phone number"}
CATEGORIES = [
    "Fake KYC update", "Fake refund / collect request", "Lottery or prize",
    "Impersonation", "Investment or job scam", "QR code sticker scam", "Other",
]

VPA_RE = re.compile(r"(?<![\w.\-])[\w.\-]{2,}@[a-z][a-z0-9]{1,}(?![\w\-]|\.[a-z])", re.I)
PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[\-\s]?)?([6-9]\d{4}[\-\s]?\d{5})(?!\d)")


def normalise(kind, value):
    """Canonical form of an indicator, or ``None`` if it is not valid."""
    value = (value or "").strip().lower()
    if kind == "vpa":
        return value if len(value) <= 190 and VPA_RE.fullmatch(value) else None
    if kind == "phone":
        match = PHONE_RE.fullmatch(value)
        return re.sub(r"\D", "", match.group(1)) if match else None
    if kind == "domain":
        if not value or " " in value or "@" in value:
            return None
        try:
            host = analyze_url(value)["host"]
        except ValueError:
            return None
        host = host[4:] if host.startswith("www.") else host
        return host if "." in host and len(host) <= 190 else None
    return None


def detect_kind(value):
    for kind in ("vpa", "phone", "domain"):
        norm = normalise(kind, value)
        if norm:
            return kind, norm
    return None, None


def is_official(domain):
    return any(domain == d or domain.endswith("." + d) for d in OFFICIAL_DOMAINS)


def indicators_in(text):
    """Every UPI ID, domain and phone number mentioned in ``text``."""
    text = text or ""
    found = set()
    for match in VPA_RE.findall(text):
        found.add(("vpa", match.lower()))
    for match in PHONE_RE.findall(text):
        found.add(("phone", re.sub(r"\D", "", match)))
    for url in extract_urls(VPA_RE.sub(" ", text)):
        norm = normalise("domain", url)
        if norm and not is_official(norm):
            found.add(("domain", norm))
    return found


def status_of(kind, value):
    """Everything known about one indicator."""
    curated = BlocklistEntry.query.filter_by(kind=kind, value=value).first()
    reports = ScamReport.query.filter(ScamReport.kind == kind, ScamReport.value == value,
                                      ScamReport.status != "rejected").all()
    reporters = len({r.user_id for r in reports})
    verified = any(r.status == "approved" for r in reports)
    return {
        "kind": kind, "value": value, "curated": curated,
        "reporters": reporters, "verified": verified,
        "active": verified or reporters >= REPORT_THRESHOLD,
        "categories": sorted({r.category for r in reports}),
    }


def flagged(limit=40):
    """Recently reported indicators that have reached the bar for publication."""
    rows = (db.session.query(ScamReport.kind, ScamReport.value)
            .filter(ScamReport.status != "rejected")
            .group_by(ScamReport.kind, ScamReport.value)
            .order_by(func.max(ScamReport.created_at).desc()).limit(200).all())
    out = []
    for kind, value in rows:
        info = status_of(kind, value)
        if info["active"]:
            out.append({**info, "label": KINDS[kind], "display": mask(kind, value)})
        if len(out) >= limit:
            break
    return out


def signals_for(text):
    """Risk signals contributed by the blocklist and community reports."""
    signals = []
    low = (text or "").lower()

    for entry in BlocklistEntry.query.filter_by(kind="keyword").all():
        if entry.value.lower() in low:
            signals.append({"code": "known_bad", "weight": entry.severity, "hits": [entry.value]})

    for kind, value in sorted(indicators_in(text)):
        info = status_of(kind, value)
        if info["curated"]:
            signals.append({"code": "known_bad", "weight": info["curated"].severity,
                            "hits": [value]})
        elif info["active"]:
            signals.append({"code": "community_reported",
                            "weight": 45 if info["verified"] else 25, "hits": [value]})

    signals.sort(key=lambda s: s["weight"], reverse=True)
    return signals[:3]


def mask(kind, value):
    if kind == "phone":
        return value[:2] + "••••••" + value[-2:]
    return value
