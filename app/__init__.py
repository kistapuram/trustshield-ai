"""TrustShield AI - Flask application factory."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import click
from flask import Flask, g, request, session
from sqlalchemy import inspect, text
from werkzeug.middleware.proxy_fix import ProxyFix

from config import Config
from .extensions import db, login_manager
from .security import init_security


def create_app(config_class=Config):
    app = Flask(__name__, instance_relative_config=False)
    app.config.from_object(config_class)

    Path(app.config["MODEL_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["UPLOAD_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(app.root_path).parent.joinpath("instance").mkdir(parents=True, exist_ok=True)

    if app.config.get("TRUST_PROXY"):
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

    db.init_app(app)
    login_manager.init_app(app)

    # --- ML service (loaded once, shared across requests) ---------------
    from .ml import GuardianService
    app.guardian = GuardianService(app.config["MODEL_DIR"])

    # --- blueprints ------------------------------------------------------
    from .blueprints.main import bp as main_bp
    from .blueprints.auth import bp as auth_bp
    from .blueprints.detect import bp as detect_bp
    from .blueprints.api import bp as api_bp
    from .blueprints.ai import bp as ai_bp
    from .blueprints.tools import bp as tools_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(auth_bp, url_prefix="/auth")
    app.register_blueprint(detect_bp)
    app.register_blueprint(api_bp, url_prefix="/api")
    app.register_blueprint(ai_bp)
    app.register_blueprint(tools_bp)
    init_security(app)

    # --- language handling ------------------------------------------------
    from .ml.explainer import available_languages, catalog, t

    @app.before_request
    def resolve_language():
        from flask_login import current_user
        lang = request.args.get("lang") or session.get("lang")
        if not lang and current_user.is_authenticated:
            lang = current_user.language
        if lang not in app.config["SUPPORTED_LANGUAGES"]:
            lang = app.config["DEFAULT_LANGUAGE"]
        session["lang"] = lang
        g.lang = lang
        g.catalog = catalog(lang)

        if current_user.is_authenticated:
            current_user.last_seen = datetime.utcnow()
            try:
                db.session.commit()
            except Exception:
                db.session.rollback()

    @app.context_processor
    def inject_globals():
        def _t(*keys, default=""):
            return t(getattr(g, "lang", "en"), *keys, default=default)

        return {
            "t": _t,
            "lang": getattr(g, "lang", "en"),
            "languages": app.config["SUPPORTED_LANGUAGES"],
            "lang_meta": available_languages(),
            "now": datetime.utcnow(),
            "guardian_status": app.guardian.status,
            "ai_enabled": bool(app.config["GEMINI_API_KEY"]),
        }

    @app.template_filter("band_color")
    def band_color(band):
        return {"low": "emerald", "medium": "amber", "high": "rose"}.get(band, "slate")

    @app.template_filter("tojson_safe")
    def tojson_safe(value):
        return json.dumps(value, ensure_ascii=False, default=str)

    @app.template_filter("humantime")
    def humantime(dt):
        if not dt:
            return ""
        delta = datetime.utcnow() - dt
        secs = delta.total_seconds()
        if secs < 60:
            return "just now"
        if secs < 3600:
            return f"{int(secs // 60)} min ago"
        if secs < 86400:
            return f"{int(secs // 3600)} hr ago"
        if secs < 604800:
            return f"{int(secs // 86400)} d ago"
        return dt.strftime("%d %b %Y")

    # --- error handlers ----------------------------------------------------
    from flask import render_template

    @app.errorhandler(404)
    def not_found(_):
        return render_template("error.html", code=404,
                               message="That page does not exist."), 404

    @app.errorhandler(400)
    def bad_request(_):
        return render_template("error.html", code=400,
                               message="That form expired. Please go back, refresh and try again."), 400

    @app.errorhandler(403)
    def forbidden(_):
        return render_template("error.html", code=403,
                               message="You do not have access to that page."), 403

    @app.errorhandler(429)
    def too_many(_):
        return render_template("error.html", code=429,
                               message="Too many attempts. Please wait a minute and try again."), 429

    @app.errorhandler(413)
    def too_large(_):
        return render_template("error.html", code=413,
                               message="That file is too large. Please upload an image under 8 MB."), 413

    @app.errorhandler(500)
    def server_error(_):
        db.session.rollback()
        return render_template("error.html", code=500,
                               message="Something went wrong on our side."), 500

    # --- CLI ----------------------------------------------------------------
    @app.cli.command("init-db")
    def init_db():
        """Create all database tables."""
        db.create_all()
        print("Database ready.")

    @app.cli.command("make-admin")
    @click.argument("email")
    def make_admin(email):
        """Give an existing account access to /admin."""
        from .models import User
        user = User.query.filter_by(email=email.strip().lower()).first()
        if not user:
            raise click.ClickException("No account with that email.")
        user.is_admin = True
        db.session.commit()
        print("Done.")

    with app.app_context():
        db.create_all()
        _upgrade_schema()
        if not app.testing:
            ensure_admin(app.config.get("ADMIN_EMAIL"), app.config.get("ADMIN_PASSWORD"))

    return app


def _upgrade_schema():
    """Add columns introduced after a database was first created."""
    columns = {c["name"] for c in inspect(db.engine).get_columns("detections")}
    if "guest_id" not in columns:
        db.session.execute(text("ALTER TABLE detections ADD COLUMN guest_id VARCHAR(32)"))
        db.session.commit()


def ensure_admin(email, password):
    """Create the administrator named in the environment, if there is one."""
    from .models import User
    email = (email or "").strip().lower()
    if not email or len(password or "") < 10:
        return
    if User.query.filter_by(email=email).first():
        return  # never promote an account someone else may have registered
    user = User(name="Administrator", email=email, is_admin=True)
    user.set_password(password)
    db.session.add(user)
    db.session.commit()
