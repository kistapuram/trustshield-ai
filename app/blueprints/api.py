"""JSON API.

Every endpoint returns the same shape the web UI renders, so the analysis
engine can be embedded in a mobile app or a bank's own client.
"""
from __future__ import annotations

import base64
import binascii

from flask import Blueprint, current_app, g, jsonify, request
from flask_login import current_user

from ..community import signals_for
from ..extensions import db
from ..models import Detection
from ..security import owns, rate_limit, scoped_detections
from ..blueprints.detect import _record, _upi_context_from_form

bp = Blueprint("api", __name__)


@bp.before_request
def _members_only():
    """Everything except the status probe needs a signed-in session."""
    if request.endpoint != "api.status" and not current_user.is_authenticated:
        return jsonify({"error": "Please sign in to use this feature."}), 401


def _lang():
    """Resolve the language without assuming a JSON body.

    ``request.json`` raises 415 on multipart uploads, so the body is read
    permissively and the form is consulted too.
    """
    body = request.get_json(silent=True) or {}
    return (request.args.get("lang") or body.get("lang")
            or request.form.get("lang") or g.lang)


@bp.route("/status")
def status():
    return jsonify({
        "service": "TrustShield AI",
        "version": "1.0.0",
        **current_app.guardian.status,
        "languages": list(current_app.config["SUPPORTED_LANGUAGES"].keys()),
        "risk_bands": current_app.config["RISK_BANDS"],
    })


@bp.route("/check/sms", methods=["POST"])
@rate_limit(30, bucket="api")
def check_sms():
    data = request.get_json(silent=True) or request.form
    text = (data.get("message") or data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Field 'message' is required."}), 400
    if len(text) > 5000:
        return jsonify({"error": "Message exceeds the 5000 character limit."}), 400

    result = current_app.guardian.check_sms(text, _lang(), intel=signals_for)
    det = _record(result, raw_input=text)
    return jsonify(_serialise(result, det))


@bp.route("/check/qr", methods=["POST"])
@rate_limit(30, bucket="api")
def check_qr():
    payload = None
    image_bytes = None

    if request.files.get("image"):
        image_bytes = request.files["image"].read()
        payload = (request.form.get("payload") or "").strip() or None
    else:
        data = request.get_json(silent=True) or request.form
        payload = (data.get("payload") or data.get("text") or "").strip() or None
        b64 = data.get("image_base64")
        if b64:
            try:
                if "," in b64:
                    b64 = b64.split(",", 1)[1]
                image_bytes = base64.b64decode(b64)
            except (binascii.Error, ValueError):
                return jsonify({"error": "image_base64 is not valid base64."}), 400

    if not payload and not image_bytes:
        return jsonify({"error": "Provide 'payload' text or an image."}), 400

    result = current_app.guardian.check_qr(payload=payload,
                                           image_bytes=image_bytes, lang=_lang(),
                                           intel=signals_for)
    if result.get("error"):
        return jsonify({"error": result["error"]}), 422

    det = _record(result)
    return jsonify(_serialise(result, det))


@bp.route("/qr/decode", methods=["POST"])
@rate_limit(150, bucket="decode")
def decode_only():
    """Decode a camera frame without scoring or storing anything.

    The live scanner polls this while the camera is open, so it must stay
    cheap and must not create a Detection row on every frame. Once a code is
    found the client submits it through the normal check flow.
    """
    from ..ml.qr_engine import decode_image

    image_bytes = None
    if request.files.get("image"):
        image_bytes = request.files["image"].read()
    else:
        data = request.get_json(silent=True) or {}
        b64 = data.get("image_base64")
        if b64:
            try:
                if "," in b64:
                    b64 = b64.split(",", 1)[1]
                image_bytes = base64.b64decode(b64)
            except (binascii.Error, ValueError):
                return jsonify({"error": "image_base64 is not valid base64."}), 400

    if not image_bytes:
        return jsonify({"error": "No image supplied."}), 400

    payloads, error = decode_image(image_bytes)
    return jsonify({"found": bool(payloads), "payloads": payloads, "error": error})


@bp.route("/check/upi", methods=["POST"])
@rate_limit(30, bucket="api")
def check_upi():
    data = request.get_json(silent=True) or request.form
    ctx = _upi_context_from_form(_Form(data))
    if not ctx["payee_vpa"] and not ctx["amount"]:
        return jsonify({"error": "Provide at least 'payee_vpa' or 'amount'."}), 400

    result = current_app.guardian.check_upi(ctx, _lang(), intel=signals_for)
    det = _record(result)
    return jsonify(_serialise(result, det))


@bp.route("/history")
def history():
    limit = max(1, min(request.args.get("limit", 25, type=int), 200))
    q = scoped_detections()
    rows = q.order_by(Detection.created_at.desc()).limit(limit).all()
    return jsonify({"count": len(rows), "detections": [d.to_dict() for d in rows]})


@bp.route("/detection/<int:det_id>")
def detection(det_id):
    det = db.session.get(Detection, det_id)
    if det is None:
        return jsonify({"error": "Not found."}), 404
    if not owns(det):
        return jsonify({"error": "Not permitted."}), 403
    return jsonify(det.to_dict())


# ---------------------------------------------------------------------------
class _Form(dict):
    """Adapter so JSON bodies work with the form-oriented context builder."""

    def get(self, key, default=None):
        val = super().get(key, default)
        if isinstance(val, bool):
            return "yes" if val else "no"
        return val


def _serialise(result, det):
    return {
        "detection_id": det.id,
        "channel": result["channel"],
        "risk_score": result["risk_score"],
        "risk_band": result["risk_band"],
        "confidence": result["confidence"],
        "model_available": result.get("model_available"),
        "ml_probability": result.get("ml_probability"),
        "rule_score": result.get("rule_score"),
        "input_preview": result.get("input_preview"),
        "explanation": result["explanation"],
        "details": result.get("details", {}),
    }
