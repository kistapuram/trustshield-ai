"""CSRF protection, rate limiting, ownership checks and response headers."""
from __future__ import annotations

import hmac
import secrets
import threading
import time
from collections import defaultdict, deque
from functools import wraps

from flask import abort, current_app, jsonify, request, session
from flask_login import current_user

_hits: dict = defaultdict(deque)
_lock = threading.Lock()


# -- CSRF -----------------------------------------------------------------
def csrf_token():
    if "_csrf" not in session:
        session["_csrf"] = secrets.token_urlsafe(32)
    return session["_csrf"]


def _check_csrf():
    # The JSON API is meant for non-browser clients; SameSite=Lax cookies stop
    # another site from using it with a visitor's session.
    if request.method != "POST" or request.blueprint == "api":
        return
    if current_app.testing and not current_app.config.get("CSRF_IN_TESTS"):
        return
    sent = request.headers.get("X-CSRFToken") or request.form.get("csrf_token") or ""
    expected = session.get("_csrf") or ""
    if not expected or not hmac.compare_digest(sent.encode(), expected.encode()):
        abort(400)


# -- rate limiting ----------------------------------------------------------
def rate_limit(limit, window=60, bucket=None):
    """Allow ``limit`` POSTs per ``window`` seconds per client address.

    In-memory, so it applies per server process. Enough for a single-instance
    deployment; a shared store would be needed to scale out.
    """
    def decorate(view):
        @wraps(view)
        def wrapper(*args, **kwargs):
            if request.method == "POST" and not current_app.testing:
                key = (bucket or view.__name__, request.remote_addr)
                now = time.monotonic()
                with _lock:
                    queue = _hits[key]
                    while queue and now - queue[0] > window:
                        queue.popleft()
                    blocked = len(queue) >= limit
                    if not blocked:
                        queue.append(now)
                if blocked:
                    if request.blueprint in ("api", "ai"):
                        return jsonify({"error": "Too many requests. Please wait a minute."}), 429
                    abort(429)
            return view(*args, **kwargs)
        return wrapper
    return decorate


# -- ownership --------------------------------------------------------------
def guest_id():
    """Stable per-browser identifier so guests only ever see their own checks."""
    if "gid" not in session:
        session["gid"] = secrets.token_hex(16)
        session.permanent = True
    return session["gid"]


def owns(det):
    if det.user_id:
        return current_user.is_authenticated and det.user_id == current_user.id
    return bool(det.guest_id) and det.guest_id == session.get("gid")


def scoped_detections():
    """Detections belonging to the current user, or to this guest browser."""
    from .models import Detection
    if current_user.is_authenticated:
        return Detection.query.filter_by(user_id=current_user.id)
    return Detection.query.filter_by(user_id=None, guest_id=guest_id())


def safe_next(target):
    return bool(target) and target.startswith("/") and not target.startswith(("//", "/\\"))


def init_security(app):
    app.before_request(_check_csrf)
    app.jinja_env.globals["csrf_token"] = csrf_token

    @app.after_request
    def headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("X-Frame-Options", "DENY")
        resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        resp.headers.setdefault("Permissions-Policy", "camera=(self), microphone=(), geolocation=()")
        if request.is_secure:
            resp.headers.setdefault("Strict-Transport-Security", "max-age=31536000")
        return resp
