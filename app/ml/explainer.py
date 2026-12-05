"""Turns raw detection signals into a localised, human explanation.

Every engine emits signals as ``{code, weight, ...}``. The explainer looks the
code up in the language catalogue, so the *same* detection renders in English,
Hindi or Telugu without the engines knowing anything about language.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

I18N_DIR = Path(__file__).resolve().parent.parent / "i18n"
DEFAULT_LANG = "en"


@lru_cache(maxsize=8)
def catalog(lang):
    """Load (and cache) a language catalogue, falling back to English."""
    path = I18N_DIR / f"{lang}.json"
    if not path.exists():
        path = I18N_DIR / f"{DEFAULT_LANG}.json"
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def available_languages():
    langs = {}
    for path in sorted(I18N_DIR.glob("*.json")):
        try:
            with path.open(encoding="utf-8") as fh:
                meta = json.load(fh).get("meta", {})
            langs[meta.get("code", path.stem)] = meta
        except Exception:
            continue
    return langs


def t(lang, *keys, default=""):
    """Look up a dotted path in the catalogue with an English fallback."""
    for source in (catalog(lang), catalog(DEFAULT_LANG)):
        node = source
        ok = True
        for key in keys:
            if isinstance(node, dict) and key in node:
                node = node[key]
            else:
                ok = False
                break
        if ok and node not in (None, ""):
            return node
    return default


def signal_text(code, lang, fallback=""):
    return t(lang, "signals", code, default=fallback or code.replace("_", " "))


def build_explanation(channel, risk, signals, lang=DEFAULT_LANG, extra_context=None):
    """Assemble the full localised explanation payload for a detection.

    ``risk`` is the dict returned by ``risk_engine.fuse``.
    """
    lang = lang if (I18N_DIR / f"{lang}.json").exists() else DEFAULT_LANG
    band = risk["risk_band"]

    ranked = sorted(
        [s for s in signals if s.get("weight", 0) > 0],
        key=lambda s: s.get("weight", 0),
        reverse=True,
    )

    reasons = []
    seen = set()
    for sig in ranked:
        code = sig.get("code", "")
        if code in seen:
            continue
        seen.add(code)
        reasons.append({
            "code": code,
            "weight": int(sig.get("weight", 0)),
            "text": signal_text(code, lang, sig.get("text", "")),
            "evidence": sig.get("hits") or ([] if not sig.get("text") else []),
        })
        if len(reasons) >= 7:
            break

    verdict = t(lang, "bands", band, "verdict")
    summary = t(lang, "bands", band, "summary")
    action = t(lang, "bands", band, "action")

    # The headline sentence: verdict + the single strongest reason, which is
    # the product's core promise ("explain *why*").
    if reasons:
        headline = f"{verdict}. {reasons[0]['text']}"
    else:
        headline = f"{verdict}. {t(lang, 'ui', 'no_issues')}"

    return {
        "language": lang,
        "band": band,
        "band_label": t(lang, "bands", band, "label"),
        "verdict": verdict,
        "headline": headline,
        "summary": summary,
        "action": action,
        "reasons": reasons,
        "channel_label": t(lang, "channels", channel, default=channel.upper()),
        "tips": t(lang, "tips", "items", default=[]),
        "tips_title": t(lang, "tips", "title", default="Remember"),
        "context": extra_context or {},
    }
