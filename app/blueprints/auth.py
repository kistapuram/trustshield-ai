"""Authentication: register, sign in, sign out, settings."""
from __future__ import annotations

import re

from flask import (Blueprint, current_app, flash, redirect, render_template,
                   request, session, url_for)
from flask_login import current_user, login_required, login_user, logout_user

from ..extensions import db
from ..models import User
from ..security import rate_limit, safe_next

bp = Blueprint("auth", __name__)

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[a-zA-Z]{2,}$")


@bp.route("/register", methods=["GET", "POST"])
@rate_limit(5, bucket="register")
def register():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))

    if request.method == "POST":
        name = (request.form.get("name") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        phone = (request.form.get("phone") or "").strip()
        language = request.form.get("language") or current_app.config["DEFAULT_LANGUAGE"]

        errors = []
        if len(name) < 2:
            errors.append("Please enter your name.")
        if not EMAIL_RE.match(email):
            errors.append("Please enter a valid email address.")
        if len(password) < 8:
            errors.append("Password must be at least 8 characters.")
        if User.query.filter_by(email=email).first():
            errors.append("An account with that email already exists.")
        if language not in current_app.config["SUPPORTED_LANGUAGES"]:
            language = current_app.config["DEFAULT_LANGUAGE"]

        if errors:
            for err in errors:
                flash(err, "error")
            return render_template("auth/register.html", form=request.form), 400

        user = User(name=name, email=email, phone=phone or None, language=language)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()

        login_user(user, remember=True)
        session["lang"] = language
        flash(f"Welcome to TrustShield, {name.split()[0]}.", "success")
        return redirect(url_for("main.dashboard"))

    return render_template("auth/register.html", form={})


@bp.route("/login", methods=["GET", "POST"])
@rate_limit(10, bucket="login")
def login():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))

    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        remember = bool(request.form.get("remember"))

        user = User.query.filter_by(email=email).first()
        if user is None or not user.check_password(password):
            flash("Incorrect email or password.", "error")
            return render_template("auth/login.html", form=request.form), 401

        login_user(user, remember=remember)
        session["lang"] = user.language
        nxt = request.args.get("next")
        if safe_next(nxt):
            return redirect(nxt)
        return redirect(url_for("main.dashboard"))

    return render_template("auth/login.html", form={})


@bp.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been signed out.", "info")
    return redirect(url_for("main.index"))


@bp.route("/settings", methods=["GET", "POST"])
@login_required
def settings():
    if request.method == "POST":
        name = (request.form.get("name") or "").strip()
        phone = (request.form.get("phone") or "").strip()
        language = request.form.get("language") or current_user.language
        password = request.form.get("password") or ""

        if name:
            current_user.name = name
        current_user.phone = phone or None
        if language in current_app.config["SUPPORTED_LANGUAGES"]:
            current_user.language = language
            session["lang"] = language
        if password:
            if len(password) < 8:
                flash("Password must be at least 8 characters.", "error")
                return redirect(url_for("auth.settings"))
            current_user.set_password(password)

        db.session.commit()
        flash("Your settings have been saved.", "success")
        return redirect(url_for("auth.settings"))

    return render_template("auth/settings.html")


@bp.route("/language/<code>")
def set_language(code):
    """Switch language for guests and signed-in users alike."""
    if code in current_app.config["SUPPORTED_LANGUAGES"]:
        session["lang"] = code
        if current_user.is_authenticated:
            current_user.language = code
            db.session.commit()
    ref = request.referrer
    if ref and ref.startswith(request.host_url):
        return redirect(ref)
    return redirect(url_for("main.index"))
