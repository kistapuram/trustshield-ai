"""Endpoints backing the optional AI features."""
from __future__ import annotations

import io

from flask import Blueprint, current_app, g, jsonify, render_template, request
from flask_login import current_user
from PIL import Image

from ..extensions import db
from ..ml import gemini
from ..models import Detection
from ..security import owns, rate_limit

bp = Blueprint("ai", __name__)

MIME = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}


def _creds():
    return current_app.config["GEMINI_API_KEY"], current_app.config["GEMINI_MODEL"]


@bp.route("/assistant")
def assistant():
    return render_template("assistant.html")


@bp.route("/ai/ask", methods=["POST"])
@rate_limit(12, bucket="ai")
def ask():
    data = request.get_json(silent=True)
    data = data if isinstance(data, dict) else {}
    question = str(data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "Type a question first."}), 400
    if len(question) > 800:
        return jsonify({"error": "Please keep questions under 800 characters."}), 400

    detection = None
    if data.get("detection_id") not in (None, ""):
        try:
            detection = db.session.get(Detection, int(data["detection_id"]))
        except (TypeError, ValueError, OverflowError):
            detection = None
        if detection is None or not owns(detection):
            return jsonify({"error": "That check was not found."}), 404

    history = data.get("history")
    history = [h for h in history if isinstance(h, dict)] if isinstance(history, list) else []
    try:
        answer = gemini.ask(*_creds(), question, lang=g.lang, history=history,
                            detection=detection)
    except gemini.GeminiError as exc:
        return jsonify({"error": str(exc)}), 503
    return jsonify({"answer": answer})


@bp.route("/ai/screenshot", methods=["POST"])
@rate_limit(6, bucket="ai-image")
def screenshot():
    if not current_user.is_authenticated:
        return jsonify({"error": "Please sign in to scan screenshots."}), 401
    upload = request.files.get("image")
    if not upload:
        return jsonify({"error": "Choose a screenshot first."}), 400
    raw = upload.read()
    try:
        with Image.open(io.BytesIO(raw)) as img:
            mime = MIME.get(img.format)
    except Exception:
        mime = None
    if not mime:
        return jsonify({"error": "Please upload a PNG, JPG or WEBP screenshot."}), 400
    try:
        text = gemini.read_screenshot(*_creds(), raw, mime)
    except gemini.GeminiError as exc:
        return jsonify({"error": str(exc)}), 503
    if not text:
        return jsonify({"error": "No message text was found in that image."}), 422
    return jsonify({"text": text})
