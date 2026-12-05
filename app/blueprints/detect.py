"""The three detection channels: SMS, QR and UPI."""
from __future__ import annotations

from flask import (Blueprint, current_app, flash, g, jsonify, redirect,
                   render_template, request, url_for)
from flask_login import current_user, login_required

from ..community import signals_for
from ..extensions import db
from ..models import Detection, Feedback
from ..security import guest_id, owns, rate_limit

bp = Blueprint("detect", __name__)

SMS_EXAMPLES = [
    {
        "label": "KYC expiry scam",
        "text": "Dear Customer, your SBI KYC has expired. Your account will be BLOCKED today. "
                "Update KYC immediately at http://sbi-kyc-update.xyz/verify or call +919812345678.",
    },
    {
        "label": "Fake refund / collect request",
        "text": "Your Amazon order is cancelled. Refund of Rs.4,499 initiated. "
                "Accept the refund request sent to your UPI app and enter your UPI PIN to receive the money.",
    },
    {
        "label": "Lottery lure",
        "text": "Congratulations! You have won Rs.25,00,000 in the KBC lucky draw. "
                "To claim your prize send your bank account details and Aadhaar to +919900112233 now. Hurry!",
    },
    {
        "label": "Genuine bank alert",
        "text": "Rs.2,340 debited from A/c XX4417 on 12-09-2025 to SWIGGY UPI Ref 452318996621. "
                "Avl Bal Rs.18,902. Not you? Call the helpline printed on your passbook. -HDFC Bank",
    },
    {
        "label": "Genuine OTP",
        "text": "882134 is your OTP for a transaction of Rs.1,299 at Flipkart. Valid for 10 minutes. "
                "Do not share this OTP with anyone. -ICICI Bank",
    },
]

QR_EXAMPLES = [
    {
        "label": "Sticker scam (locked amount)",
        "text": "upi://pay?pa=refund.helpdesk@ybl&pn=Amazon%20Refund&am=4999&cu=INR&tn=Urgent%20refund%20claim",
    },
    {
        "label": "Auto-debit mandate",
        "text": "upi://mandate?pa=quickcash9281@axl&pn=Quick%20Cash&am=2500&cu=INR"
                "&mandate=1&validitystart=01092025&validityend=01092027&recur=MONTHLY",
    },
    {
        "label": "Phishing website",
        "text": "http://npci-upi-refund.top/claim?ref=8821&verify=account",
    },
    {
        "label": "Genuine merchant QR",
        "text": "upi://pay?pa=q83746251@ybl&pn=Sharma%20General%20Store&mc=5411&tid=TXN8821736&cu=INR",
    },
]


def _record(result, raw_input=None):
    """Persist a detection and return the saved row."""
    det = Detection(
        user_id=current_user.id if current_user.is_authenticated else None,
        guest_id=None if current_user.is_authenticated else guest_id(),
        channel=result["channel"],
        risk_score=result["risk_score"],
        risk_band=result["risk_band"],
        verdict=result["explanation"]["verdict"],
        confidence=result.get("confidence", 0.0),
        input_preview=result.get("input_preview", "")[:400],
        raw_input=(raw_input if raw_input is not None else result.get("raw_input"))or "",
        explanation=result["explanation"]["headline"],
        language=result["explanation"]["language"],
    )
    det.signals = [
        {"code": r["code"], "weight": r["weight"], "text": r["text"]}
        for r in result["explanation"]["reasons"]
    ]
    det.details = result.get("details", {})
    db.session.add(det)
    db.session.commit()
    return det


# ---------------------------------------------------------------------------
# SMS
# ---------------------------------------------------------------------------
@bp.route("/check/sms", methods=["GET", "POST"])
@login_required
@rate_limit(30, bucket="check")
def sms():
    result = None
    detection = None
    text = ""

    if request.method == "POST":
        text = (request.form.get("message") or "").strip()
        if not text:
            flash("Please paste the message you want to check.", "error")
        elif len(text) > 5000:
            flash("That message is too long to analyse (limit 5000 characters).", "error")
        else:
            result = current_app.guardian.check_sms(text, g.lang, intel=signals_for)
            detection = _record(result, raw_input=text)

    return render_template("sms.html", result=result, detection=detection,
                           text=text, examples=SMS_EXAMPLES)


# ---------------------------------------------------------------------------
# QR
# ---------------------------------------------------------------------------
@bp.route("/check/qr", methods=["GET", "POST"])
@login_required
@rate_limit(30, bucket="check")
def qr():
    result = None
    detection = None
    payload = ""

    if request.method == "POST":
        payload = (request.form.get("payload") or "").strip()
        image_bytes = None
        upload = request.files.get("image")

        if upload and upload.filename:
            ext = upload.filename.rsplit(".", 1)[-1].lower()
            if ext not in current_app.config["ALLOWED_IMAGE_EXTENSIONS"]:
                flash("Please upload a PNG, JPG, GIF, BMP or WEBP image.", "error")
                return render_template("qr.html", result=None, detection=None,
                                       payload=payload, examples=QR_EXAMPLES)
            image_bytes = upload.read()

        if not payload and not image_bytes:
            flash("Upload a QR code image or paste its text.", "error")
        else:
            result = current_app.guardian.check_qr(
                payload=payload or None, image_bytes=image_bytes, lang=g.lang,
                intel=signals_for)
            if result.get("error"):
                flash(result["error"], "error")
                result = None
            else:
                detection = _record(result)

    return render_template("qr.html", result=result, detection=detection,
                           payload=payload, examples=QR_EXAMPLES)


# ---------------------------------------------------------------------------
# UPI
# ---------------------------------------------------------------------------
def _upi_context_from_form(form):
    def flag(name):
        return form.get(name) in ("on", "yes", "1", "true", "True")

    def num(name, default=0.0):
        try:
            return float(form.get(name) or default)
        except (TypeError, ValueError):
            return default

    return {
        "amount": num("amount"),
        "payee_vpa": (form.get("payee_vpa") or "").strip(),
        "payee_name": (form.get("payee_name") or "").strip(),
        "request_type": form.get("request_type") or "pay",
        "initiated_by": form.get("initiated_by") or "me",
        "first_time": flag("first_time"),
        "in_contacts": flag("in_contacts"),
        "note": (form.get("note") or "").strip(),
        "new_device": flag("new_device"),
        "unusual_location": flag("unusual_location"),
        "txn_count_24h": num("txn_count_24h"),
        "failed_attempts_24h": num("failed_attempts_24h"),
        "beneficiary_reports": num("beneficiary_reports"),
    }


@bp.route("/check/upi", methods=["GET", "POST"])
@login_required
@rate_limit(30, bucket="check")
def upi():
    result = None
    detection = None
    form = {}

    if request.method == "POST":
        form = request.form.to_dict()
        ctx = _upi_context_from_form(request.form)

        if not ctx["payee_vpa"] and not ctx["amount"]:
            flash("Enter at least the payee UPI ID or the amount.", "error")
        else:
            result = current_app.guardian.check_upi(ctx, g.lang, intel=signals_for)
            detection = _record(result)

    return render_template("upi.html", result=result, detection=detection, form=form)


# ---------------------------------------------------------------------------
# post-result actions
# ---------------------------------------------------------------------------
@bp.route("/detection/<int:det_id>/action", methods=["POST"])
@login_required
def record_action(det_id):
    det = db.session.get(Detection, det_id)
    if det is None or not owns(det):
        return jsonify({"ok": False, "error": "not found"}), 404

    action = (request.json or request.form).get("action")
    if action in ("proceeded", "blocked"):
        det.user_action = action
        db.session.commit()
        return jsonify({"ok": True, "action": action})
    return jsonify({"ok": False, "error": "invalid action"}), 400


@bp.route("/detection/<int:det_id>/feedback", methods=["POST"])
@login_required
def record_feedback(det_id):
    det = db.session.get(Detection, det_id)
    if det is None or not owns(det):
        return jsonify({"ok": False, "error": "not found"}), 404

    data = request.json or request.form
    agrees = str(data.get("agrees")).lower() in ("true", "1", "yes")
    fb = Feedback(
        detection_id=det.id,
        user_id=current_user.id if current_user.is_authenticated else None,
        agrees=agrees,
        note=(data.get("note") or "")[:500],
    )
    db.session.add(fb)
    db.session.commit()
    return jsonify({"ok": True})
