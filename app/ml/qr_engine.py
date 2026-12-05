"""QR code decoding and security analysis.

Decoding uses OpenCV's QR detector (single and multi-code), so no external
binary such as zbar is required. Once decoded, the payload is classified and
routed to the right analyser:

* ``upi://pay?...``  -> UPI deep-link inspection (payee, amount, mandates)
* ``http(s)://...``  -> URL reputation analysis
* ``WIFI:``/``SMSTO:``/``tel:`` etc. -> action-intent risk
* anything else      -> plain text inspection

Static printed QR codes are the most common QR fraud vector in India:
a sticker pasted over a merchant's real code redirects the payment. The
analyser therefore focuses on payee identity, amount pre-filling and
mandate/collect flows rather than on the image itself.
"""
from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse, unquote

import numpy as np

from .url_analyzer import analyze_url, BRAND_TERMS

try:                                    # OpenCV is optional at import time
    import cv2
    _CV2 = True
except Exception:                       # pragma: no cover
    cv2 = None
    _CV2 = False


UPI_HANDLE_RE = re.compile(r"^([A-Za-z0-9._\-]{2,64})@([A-Za-z]{2,32})$")

# Payment service provider handles registered with NPCI.
KNOWN_PSP_HANDLES = {
    "okhdfcbank", "okicici", "oksbi", "okaxis", "ybl", "ibl", "axl", "paytm",
    "apl", "abfspay", "freecharge", "airtel", "jupiteraxis", "fam", "naviaxis",
    "sbi", "hdfcbank", "icici", "axisbank", "pnb", "barodampay", "cnrb",
    "unionbank", "kotak", "kmb", "kmbl", "idfcbank", "indus", "yesbank",
    "rbl", "federal", "fbl", "dbs", "citi", "hsbc", "timecosmos", "waaxis",
    "wahdfcbank", "waicici", "wasbi", "postbank", "aubank", "jio", "slice",
    "superyes", "tapicici", "ptyes", "ptaxis", "ptsbi", "pthdfc", "goaxb",
}

# Verified-merchant markers seen in genuine dynamic merchant QR payloads.
MERCHANT_KEYS = {"mc", "tid", "tr", "mode", "orgid", "sign", "purpose"}

ACTION_SCHEMES = {
    "tel": ("dialer", 18, "The code silently dials a phone number."),
    "sms": ("sms", 22, "The code sends an SMS from your phone, which can cost money."),
    "smsto": ("sms", 22, "The code sends an SMS from your phone, which can cost money."),
    "mailto": ("email", 10, "The code opens an email to an unknown address."),
    "wifi": ("wifi", 20, "The code joins your phone to an unknown Wi-Fi network."),
    "market": ("appstore", 26, "The code opens an app store page to install an app."),
    "intent": ("intent", 30, "The code triggers a hidden app action on your phone."),
    "javascript": ("script", 40, "The code runs a script, which is never legitimate in a QR."),
    "data": ("data", 34, "The code carries embedded data instead of a normal address."),
    "file": ("file", 30, "The code opens a file on the device."),
}


# ---------------------------------------------------------------------------
# decoding
# ---------------------------------------------------------------------------
def decode_image(image_bytes):
    """Decode every QR code in an image.

    Returns ``(payloads, error)``. ``payloads`` is a list of decoded strings.
    """
    if not _CV2:
        return [], "QR decoding is unavailable: OpenCV is not installed."
    try:
        buf = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            return [], "That file could not be read as an image."

        detector = cv2.QRCodeDetector()
        payloads = []

        ok, decoded, _, _ = detector.detectAndDecodeMulti(img)
        if ok and decoded:
            payloads = [d for d in decoded if d]

        if not payloads:
            single, _, _ = detector.detectAndDecode(img)
            if single:
                payloads = [single]

        if not payloads:
            # retry on an upscaled, contrast-boosted grayscale copy
            payloads = _retry_variants(detector, img)

        if not payloads:
            return [], "No QR code could be detected in that image. Try a sharper, closer photo."
        return payloads, None
    except Exception as exc:                       # pragma: no cover
        return [], f"Could not process the image: {exc}"


def _retry_variants(detector, img):
    """Second-chance decoding for blurry or low-contrast phone photos."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    variants = []
    for scale in (2.0, 3.0):
        variants.append(cv2.resize(gray, None, fx=scale, fy=scale,
                                   interpolation=cv2.INTER_CUBIC))
    variants.append(cv2.threshold(gray, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])
    variants.append(cv2.adaptiveThreshold(gray, 255,
                                          cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, 31, 5))
    for var in variants:
        try:
            text, _, _ = detector.detectAndDecode(var)
            if text:
                return [text]
        except Exception:
            continue
    return []


# ---------------------------------------------------------------------------
# payload analysis
# ---------------------------------------------------------------------------
def classify_payload(payload):
    """Return the payload kind: upi | url | action | text."""
    p = (payload or "").strip()
    low = p.lower()
    if low.startswith("upi://") or low.startswith("upi:"):
        return "upi"
    scheme = low.split(":", 1)[0] if ":" in low else ""
    if scheme in ("http", "https"):
        return "url"
    if scheme in ACTION_SCHEMES:
        return "action"
    if re.match(r"^(?:www\.)?[a-z0-9-]+\.[a-z]{2,}(/|$)", low):
        return "url"
    if UPI_HANDLE_RE.match(p):
        return "upi"
    return "text"


def vpa_risk(vpa):
    """Score a Virtual Payment Address. Returns ``(score, signals, parts)``."""
    signals = []
    score = 0
    vpa = (vpa or "").strip()
    match = UPI_HANDLE_RE.match(vpa)
    if not match:
        if vpa:
            signals.append({"code": "malformed_vpa", "weight": 30,
                            "text": f"'{vpa}' is not a valid UPI ID format."})
            score += 30
        return score, signals, {"local": "", "handle": ""}

    local, handle = match.group(1), match.group(2).lower()

    if handle not in KNOWN_PSP_HANDLES:
        score += 24
        signals.append({"code": "unknown_psp", "weight": 24,
                        "text": f"'@{handle}' is not a payment handle we recognise."})

    low_local = local.lower()
    for term, brand in BRAND_TERMS.items():
        if term in low_local and handle not in KNOWN_PSP_HANDLES:
            score += 22
            signals.append({"code": "vpa_brand_bait", "weight": 22,
                            "text": f"The UPI ID uses the name '{brand}' to look official."})
            break

    bait = ["refund", "cashback", "prize", "lottery", "winner", "reward",
            "kyc", "verify", "support", "helpdesk", "care", "official"]
    hit = next((b for b in bait if b in low_local), None)
    if hit:
        score += 20
        signals.append({"code": "vpa_bait_word", "weight": 20,
                        "text": f"The UPI ID contains '{hit}', a word scammers use to look trustworthy."})

    digits = sum(c.isdigit() for c in local)
    if len(local) >= 10 and digits / max(len(local), 1) > 0.55:
        score += 12
        signals.append({"code": "vpa_random", "weight": 12,
                        "text": "The UPI ID looks machine-generated rather than personal."})

    return min(score, 100), signals, {"local": local, "handle": handle}


def analyze_upi_link(payload):
    """Inspect a ``upi://pay?...`` deep link."""
    signals = []
    score = 0

    if UPI_HANDLE_RE.match(payload.strip()):
        params = {"pa": [payload.strip()]}
        parsed_query = params
    else:
        parsed = urlparse(payload)
        query = parsed.query or (parsed.path.split("?", 1)[1] if "?" in parsed.path else "")
        parsed_query = parse_qs(query, keep_blank_values=True)

    def first(key, default=""):
        vals = parsed_query.get(key) or parsed_query.get(key.upper()) or []
        return unquote(vals[0]).strip() if vals else default

    payee_vpa = first("pa")
    payee_name = first("pn")
    amount = first("am")
    currency = first("cu", "INR")
    note = first("tn")
    mode = first("mode")
    url_param = first("url")
    mc = first("mc")

    v_score, v_signals, parts = vpa_risk(payee_vpa)
    score += v_score
    signals.extend(v_signals)

    if not payee_vpa:
        score += 34
        signals.append({"code": "no_payee", "weight": 34,
                        "text": "The code does not name who the money goes to."})

    # pre-filled amount on a *static* code is the classic sticker scam
    if amount:
        try:
            amt = float(amount)
            is_merchant = bool(mc) or bool(parsed_query.get("tid") or parsed_query.get("tr"))
            if amt > 0 and not is_merchant:
                weight = 16 if amt < 2000 else 26
                score += weight
                signals.append({"code": "prefilled_amount", "weight": weight,
                                "text": f"The amount Rs.{amt:,.0f} is already filled in and you cannot change it."})
            if amt >= 20000:
                score += 12
                signals.append({"code": "high_amount", "weight": 12,
                                "text": f"This is a high-value payment of Rs.{amt:,.0f}."})
        except ValueError:
            score += 10
            signals.append({"code": "bad_amount", "weight": 10,
                            "text": "The amount in the code is not a valid number."})

    if currency and currency.upper() != "INR":
        score += 18
        signals.append({"code": "foreign_currency", "weight": 18,
                        "text": f"The code requests payment in {currency.upper()}, not rupees."})

    # a QR code should never trigger a *collect* request
    if mode and mode not in ("00", "01", "02", "04"):
        score += 14
        signals.append({"code": "unusual_mode", "weight": 14,
                        "text": "The code uses an unusual payment mode."})

    if any(k in parsed_query for k in ("mandate", "validitystart", "validityend",
                                       "amrule", "recur", "umn")):
        score += 30
        signals.append({"code": "mandate", "weight": 30,
                        "text": "This code sets up a recurring auto-debit mandate, not a one-time payment."})

    if url_param:
        rep = analyze_url(url_param)
        score += min(rep["score"], 30)
        if rep["score"] >= 20:
            signals.append({"code": "embedded_url", "weight": min(rep["score"], 30),
                            "text": f"The code also opens the website {rep['host']}, which looks unsafe."})

    if note:
        bait = ["urgent", "refund", "prize", "verify", "kyc", "penalty", "fine",
                "unblock", "reward", "cashback"]
        hit = next((b for b in bait if b in note.lower()), None)
        if hit:
            score += 12
            signals.append({"code": "note_bait", "weight": 12,
                            "text": f"The payment note uses the pressure word '{hit}'."})

    # name vs VPA mismatch
    if payee_name and parts["local"]:
        name_core = re.sub(r"[^a-z]", "", payee_name.lower())
        vpa_core = re.sub(r"[^a-z]", "", parts["local"].lower())
        if name_core and vpa_core and len(name_core) > 3 and name_core[:4] not in vpa_core:
            score += 10
            signals.append({"code": "name_vpa_mismatch", "weight": 10,
                            "text": f"The displayed name '{payee_name}' does not match the UPI ID."})

    return {
        "kind": "upi",
        "score": int(min(score, 100)),
        "signals": signals,
        "fields": {
            "payee_vpa": payee_vpa,
            "payee_name": payee_name,
            "amount": amount,
            "currency": currency,
            "note": note,
            "merchant_code": mc,
            "is_merchant": bool(mc),
        },
    }


def analyze_payload(payload):
    """Analyse one decoded QR payload of any kind."""
    payload = (payload or "").strip()
    kind = classify_payload(payload)

    if kind == "upi":
        result = analyze_upi_link(payload)
    elif kind == "url":
        rep = analyze_url(payload)
        signals = [{"code": s["code"], "weight": s["weight"], "text": s["text"]}
                   for s in rep["signals"]]
        if rep["is_official"]:
            signals = [{"code": "official_domain", "weight": 0,
                        "text": f"{rep['host']} is a recognised official website."}]
        result = {"kind": "url", "score": rep["score"], "signals": signals,
                  "fields": {"host": rep["host"], "domain": rep["domain"],
                             "is_official": rep["is_official"]}}
    elif kind == "action":
        scheme = payload.lower().split(":", 1)[0]
        code, weight, text = ACTION_SCHEMES[scheme]
        result = {"kind": "action", "score": weight,
                  "signals": [{"code": code, "weight": weight, "text": text}],
                  "fields": {"scheme": scheme}}
    else:
        signals = []
        score = 0
        low = payload.lower()
        if any(w in low for w in ("upi pin", "otp", "password", "cvv", "pin number")):
            score += 34
            signals.append({"code": "credential_text", "weight": 34,
                            "text": "The code contains instructions asking for secret codes."})
        if len(payload) > 500:
            score += 8
            signals.append({"code": "oversized", "weight": 8,
                            "text": "The code carries an unusually large amount of hidden data."})
        if not signals:
            signals.append({"code": "plain_text", "weight": 0,
                            "text": "The code contains plain text with no payment or web address."})
        result = {"kind": "text", "score": score, "signals": signals, "fields": {}}

    result["payload"] = payload
    result["payload_preview"] = payload[:240]
    return result
